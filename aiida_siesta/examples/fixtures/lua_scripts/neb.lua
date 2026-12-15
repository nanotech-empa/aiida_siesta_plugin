--[[
Example on how to use an NEB method.
--]]

--[[
Use optional 'config.lua' file to pass parameters to the script
--]]

local configEnv = {} -- to keep it separate from the global env
local f = loadfile("config.lua", "t", configEnv)
if f then
   f() -- run the chunk
   -- now configEnv should contain your data

   n_images = configEnv.number_of_internal_images_in_path
   k_spring = configEnv.neb_spring_constant
   image_label = configEnv.neb_image_file_prefix

else
   -- no 'config.lua' file found. Set defaults
   -- (to be implemented: keep defaults for variables not in config.lua

   image_label = "image_"
   -- Total  number of images
   -- (excluding initial[0] and final[n_images+1])
   n_images = 5
   k_spring  = 1

end

-- For faster access
local n_images = n_images
local k_spring = k_spring
local image_label = image_label

-- Load the FLOS module
local flos = require "flos"
-- The prefix of the files that contain the images
-- Table of image geometries
local images = {}

-- The default output label of the DM files
-- Function for reading a geometry
local read_geom = function(filename)
   local file = io.open(filename, "r")
   local na = tonumber(file:read())
   local R = flos.Array.zeros(na, 3)
   file:read()
   local i = 0

   local function get_numbers (inputstr, sep)
        if sep == nil then
                sep = "%s"
        end
        local t={}
        for str in string.gmatch(inputstr, "([^"..sep.."]+)") do
            try_number = tonumber(str)
            -- We skip over non-numbers (e.g. chemical symbols)
            if try_number then
                table.insert(t, try_number)
            end
        end
        return t
   end

   for i = 1, na do
      local line = file:read()
      if line == nil then break end

      -- Get stuff into the R
      -- We allow chemical symbols, but
      -- get the first three numbers
      local v = get_numbers(line)
      R[i][1] = v[1]
      R[i][2] = v[2]
      R[i][3] = v[3]
   end
   file:close()
   return R
end

-- Now read in the images
for i = 0, n_images + 1 do
   images[#images+1] = flos.MDStep{R=read_geom(image_label .. i .. ".xyz")}
end

-- Now we have all images...
local climbing_after = configEnv.neb_climbing_after
local NEB = flos.NEB(images, {k=k_spring, climbing=climbing_after})
-- A continuation re-evaluates the saved path as the same FLOS iteration.
local offset = configEnv.neb_iteration_offset
local segment_step = 0
if offset then
   NEB.niter = offset
end

-- Publish one complete generation. A walltime during a write leaves the
-- previous snapshot available, even if NEB.results or an XYZ is incomplete.
local function checkpoint(relaxed)
   if not offset or not siesta.IONode then return end
   local f = assert(io.open("NEB.checkpoint.tmp", "w"))
   local function write(...) assert(f:write(...)) end
   write(("FLOS-NEB-1 %d %d %d %d %d\n"):format(segment_step, NEB.niter,
         NEB._climbing, NEB.n_images + 2, relaxed and 1 or 0))
   for img = 0, NEB.n_images + 1 do
      local R = NEB[img].R
      write(("%d %d %.17g\n"):format(img, #R, NEB[img].E))
      for atom = 1, #R do
         write(("%.17g %.17g %.17g\n"):format(R[atom][1], R[atom][2], R[atom][3]))
      end
   end
   assert(f:close())
   assert(os.rename("NEB.checkpoint.tmp", "NEB.checkpoint"))
end

if siesta.IONode then
   NEB:info()
end
-- Remove global (we use NEB.n_images)
n_images = nil

-- The AiiDA script factory prepends a local selection to this chunk.
-- Plain neb.lua retains the original CG optimizer.
local optimizer = neb_optimizer or "cg"
local function new_optimizer()
   if optimizer == "cg" then
      return flos.CG{beta='PR', restart='Powell', line=flos.Line{optimizer=flos.LBFGS{H0=1./25.}}}
   elseif optimizer == "fire" then
      -- Native FLOS v0.2.2 examples/neb_simple.lua. FIRE may zero atom 1's force.
      return flos.FIRE{dt_init=1., direction="global", correct="global"}
   elseif optimizer == "lbfgs" then
      return flos.LBFGS{H0=1./50.}
   end
   error("Unknown NEB optimizer: "..tostring(optimizer))
end

-- Each image needs its own optimizer history.
local relax = {}
for i = 1, NEB.n_images do
   relax[i] = new_optimizer()
end

-- Counter for controlling which image we are currently relaxing
local current_image = 1

-- Grab the unit table of siesta (it is already created
-- by SIESTA)
local Unit = siesta.Units


function siesta_comm()

   -- This routine does exchange of data with SIESTA
   local ret_tbl = {}

   -- Do the actual communication with SIESTA
   if siesta.state == siesta.INITIALIZE then

      -- In the initialization step we request the
      -- convergence criteria
      --  MD.MaxDispl
      --  MD.MaxForceTol
      siesta.receive({"Label",
		      "geom.xa",
		      "MD.MaxDispl",
		      "MD.MaxForceTol"})

      -- Store the Label
      label = tostring(siesta.Label)

      -- Print information
      IOprint("\nLUA NEB calculator")
      IOprint("LUA/NEB optimizer "..optimizer)
      if optimizer == "fire" then
         IOprint("LUA/NEB warning: FLOS 0.2.2 FIRE zeros the force on atom 1 if all atom forces are nonzero.")
      end

      -- Ensure we update the convergence criteria
      -- from SIESTA (in this way one can ensure siesta options)
      for img = 1, NEB.n_images do
	 IOprint(("\nLUA NEB relaxation method for image %d:"):format(img))
         relax[img].tolerance = siesta.MD.MaxForceTol * Unit.Ang / Unit.eV
         relax[img].max_dF = siesta.MD.MaxDispl / Unit.Ang
         if siesta.IONode then relax[img]:info() end
      end

      -- This is only reached one time, and that it as the beginning...
      -- be sure to set the corresponding values
      siesta.geom.xa = NEB.initial.R * Unit.Ang

      IOprint("\nLUA/NEB initial state\n")
      -- force the initial image to be the first one to run
      current_image = 0
      siesta_update_DM(0, current_image)
      IOprint(NEB[current_image].R)

      ret_tbl = {'geom.xa'}

   end

   if siesta.state == siesta.MOVE then

      -- Evaluate one replica for the selected optimizer.
      -- We retrieve the current coordinates, the forces
      -- and whether the geometry has relaxed
      siesta.receive({"geom.fa",
		      "E.total",
		      "MD.Relaxed"})

      -- Store the old image that has been tested,
      -- in this way we can check whether we have moved to
      -- a new image.
      local old_image = current_image

      ret_tbl = siesta_move(siesta)

      -- we need to re-organize the DM files for faster convergence
      -- pass whether the image is the same
      siesta_update_DM(old_image, current_image)
      IOprint(NEB[current_image].R)

   end

   siesta.send(ret_tbl)
end

function siesta_move(siesta)

   -- Retrieve the atomic coordinates, forces and the energy
   local fa = flos.Array.from(siesta.geom.fa) * Unit.Ang / Unit.eV
   local E = siesta.E.total / Unit.eV

   -- First update the coordinates, forces and energy for the
   -- just calculated image
   NEB[current_image]:set{F=fa, E=E}
   if offset then
      IOprint(("LUA/NEB evaluated image %d energy %.17g"):format(current_image, E))
   end

   if current_image == 0 then
      -- Perform the final image, to retain that information
      current_image = NEB.n_images + 1

      -- Set the atomic coordinates for the final image
      siesta.geom.xa = NEB[current_image].R * Unit.Ang

      IOprint("\nLUA/NEB final state\n")
      --siesta_update_DM(0, current_image)
      -- The siesta relaxation is already not set
      return {'geom.xa'}

   elseif current_image == NEB.n_images + 1 then

      -- Start the NEB calculation
      current_image = 1

      -- Set the atomic coordinates for the final image
      siesta.geom.xa = NEB[current_image].R * Unit.Ang

      IOprint(("\nLUA/NEB running NEB image %d / %d\n"):format(current_image, NEB.n_images))

      -- The siesta relaxation is already not set
      return {'geom.xa'}

   elseif current_image < NEB.n_images then

      current_image = current_image + 1

      -- Set the atomic coordinates for the image
      siesta.geom.xa = NEB[current_image].R * Unit.Ang

      IOprint(("\nLUA/NEB running NEB image %d / %d\n"):format(current_image, NEB.n_images))

      -- The siesta relaxation is already not set
      return {'geom.xa'}

   end

   -- First we figure out how perform the NEB optimizations
   -- Now we have calculated all the systems and are ready for doing
   -- an NEB MD step

   -- Global variable to check for the NEB convergence
   -- Initially assume it has relaxed
   local relaxed = true

   IOprint("\nNEB step")
   local out_R = {}

   -- loop on all images and pass the updated forces to the mixing algorithm
   for img = 1, NEB.n_images do

      -- Get the correct NEB force (note that the relaxation
      -- methods require the negative force)
      local F = NEB:force(img, siesta.IONode)
      -- climbing(img) tests the local energy maximum alone. FLOS also
      -- checks the global iteration before applying its climbing force.
      local climbing = NEB.niter > NEB._climbing and NEB:climbing(img)
      IOprint("NEB: max F on image ".. img ..
		 (" = %10.5f, climbing = %s"):format(F:norm():max(),
						     tostring(climbing)) )

      -- A single optimizer needs no weight normalization (zero steps give 0/0).
      out_R[img] = relax[img]:optimize(NEB[img].R, F)
      relaxed = relaxed and relax[img]:optimized()

   end

   -- Before we update the coordinates we will write
   -- the current steps results to the result file
   -- (this HAS to be done before updating the coordinates)
   -- Do not end a requested CI run on the ordinary NEB force criterion.
   -- NEB.niter includes the offset when replaying a checkpoint.
   if climbing_after ~= nil and NEB.niter <= climbing_after then
      relaxed = false
   end
   NEB:save( siesta.IONode )
   segment_step = segment_step + 1
   checkpoint(relaxed)
   -- Archive the coordinates for precisely the energies just written.
   for img = 0, NEB.n_images + 1 do
      siesta_update_xyz(img)
   end

   -- Now we may copy over the coordinates (otherwise
   -- we do a consecutive update, and then overwrite)
   for img = 1, NEB.n_images do
      NEB[img]:set{R=out_R[img]}
   end

   -- Start over in case the system has not relaxed
   current_image = 1
   if relaxed then
      -- the final coordinates are returned
      siesta.geom.xa = NEB.final.R * Unit.Ang
      IOprint("\nLUA/NEB complete\n")
   else
      siesta.geom.xa = NEB[1].R * Unit.Ang
      IOprint(("\nLUA/NEB running NEB image %d / %d\n"):format(current_image, NEB.n_images))
   end

   siesta.MD.Relaxed = relaxed

   return {"geom.xa",
	   "MD.Relaxed"}
end

function file_exists(name)
   local f = io.open(name, "r")
   if f ~= nil then
      io.close(f)
      return true
   else
      return false
   end
end

-- Function for retaining the DM files for the images so that we
-- can easily restart etc.
function siesta_update_DM(old, current)

   if not siesta.IONode then
      -- only allow the IOnode to perform stuff...
      return
   end

   -- Helper function. No need to put it in the NEB package
   function file_exists(name)
     local f = io.open(name, "r")
     if f ~= nil then
       io.close(f)
       return true
     else
       return false
     end
   end

   -- Move about files so that we re-use old DM files
   local DM = label .. ".DM"
   local old_DM = DM .. "." .. tostring(old)
   local current_DM = DM .. "." .. tostring(current)
   local initial_DM = DM .. ".0"
   local final_DM = DM .. ".".. tostring(NEB.n_images+1)
   print ("The Label of Old DM is : " .. old_DM)
   print ("The Label of Current DM is : " .. current_DM)
   -- Saving initial DM
   if old==0 and current==0 and file_exists(DM) then
     print("Removing DM for Resuming")
     IOprint("Deleting " .. DM .. " for a clean restart...")
     os.execute("rm " .. DM)
   end

   if 0 <= old and old <= NEB.n_images+1 and file_exists(DM) then
      -- store the current DM for restart purposes
      IOprint("Saving " .. DM .. " to " .. old_DM)
      os.execute("mv " .. DM .. " " .. old_DM)
   elseif file_exists(DM) then
      IOprint("Deleting " .. DM .. " for a clean restart...")
      os.execute("rm " .. DM)
   end

   if file_exists(current_DM) then
      IOprint("Deleting " .. DM .. " for a clean restart...")
      if file_exists(DM) then
        os.execute("rm " .. DM)
      end
      IOprint("Restoring " .. current_DM .. " to " .. DM)
      os.execute("cp " .. current_DM .. " " .. DM)
   end

end

function siesta_update_xyz(current)
  if not siesta.IONode then
      -- only allow the IOnode to perform stuff...
      return
   end
  local xyz_label = image_label ..tostring(current)..".xyz"
  --self:_n_images=self.n_images
  --self:_check_image(image)

  local f=io.open(xyz_label,"w")
  f:write(tostring(#NEB[current].R).."\n \n")
  --f:write(tostring(initialize:self.n_images).."\n \n")
  for i=1,#NEB[current].R do
    f:write(string.format(" %19.17f",tostring(NEB[current].R[i][1])).. "   "..string.format("%19.17f",tostring(NEB[current].R[i][2]))..string.format("   %19.17f",tostring(NEB[current].R[i][3])).."\n")
 end
 f:close()
  --
end
