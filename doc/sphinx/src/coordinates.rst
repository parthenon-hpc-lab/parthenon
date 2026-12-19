.. _coordinates:

Coordinates
===========

*Parthenon currently provides three coordinates classes ``UniformCartesian``,
``UniformCylindrical``, and ``UniformSpherical``.  With small extensions,
Parthenon could support other coordinate systems defined in downstream codes.
Alternatively, coordinate systems can be incorporated in the fluid
equations such as is done
in*\ `Phoebus <https://github.com/lanl/phoebus>`__\ *.*

Coordinates are selected at compile time by passing the appropriate option to cmake.
The default coordinate system is ``UniformCartesian``.  To select an alternative, or
just to explicitly select the default, pass `-DPARTHENON_COORDINATES=OPTION` where
`OPTION` is one of `{UniformCartesian, UniformCylindrical, UniformSpherical}`.

Coordinate objects under the ``Coordinates_t`` type are created for each
meshblock. Coordinate information such as positions of different
elements within each cell (cell centers, face centers, edge centers, and
nodes), distance between elements, and integration elements (cell
widths, edge centers, face areas, and cell volumes) can be accessed from
the coordinate object for each meshblock. The coordinates object for
meshblock ``b`` in a ``SparsePack`` ``var_pack`` can be accessed via
``var_pack.GetCoordinates(b)``.

Coordinate objects provide the following API:

+-----------------------------------------------------------------------------+-----------------------------------------------------+
| Function                                                                    | Description                                         |
+=============================================================================+=====================================================+
| | ``Real Dx<dir>()``                                                        |                                                     |
| | ``Real Dx(int dir)``                                                      | Coordinate spacing between grid lines               |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Dxc<dir>(int idx)``                                                |                                                     |
| | ``Real Dxc<dir>(int k, int j, int i)``                                    |                                                     |
| | ``Real Dxc(int dir, int k, int j, int i)``                                | Spacing between volume centroids                    |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Dxf<dir>(int idx)``                                                |                                                     |
| | ``Real Dxf<dir>(int k, int j, int i)``                                    | Spacing between faces                               |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Xc<dir>(int idx)``                                                 |                                                     |
| | ``Real Xc<dir>(int k, int j, int i)``                                     | Volume centroid position                            |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Xf<dir, face>(int idx)``                                           |                                                     |
| | ``Real Xf<dir, face>(int k, int j, int i)``                               |                                                     |
| | ``Real Xf<dir>(int k,int j,int i) = Xf<dir,dir>(k,j,i)``                  | Face centroid position                              |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real X<dir, TopologicalElement>(int idx)``                              |                                                     |
| | ``Real X<dir, TopologicalElement>(int k, int j, int i)``                  | Position associated with `TopologicalElement`       |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Scale<dir, TopologicalElement>(int k, int j, int i)``              |                                                     |
| | ``Real Scale<TopologicalElement>(int dir, int k, int j, int i)``          | Scale factor                                        |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real CellWidth<dir>(int k, int j, int i)``                              |                                                     |
| | ``Real CellWidth(int dir, int k, int j, int i)``                          | Physical width of cell                              |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real EdgeLength<dir>(int k, int j, int i)``                             |                                                     |
| | ``Real EdgeLength(int dir, int k, int j, int i)``                         | Physical length of edge                             |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real FaceArea<dir>(int k, int j, int i)``                               |                                                     |
| | ``Real FaceArea(int dir, int k, int j, int i)``                           | Area of face                                        |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| ``Real CellVolume(int k, int j, int i)``                                    | Volume of cell                                      |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| | ``Real Volume<TopologicalElement>(int k, int j, int i)``                  |                                                     |
| | ``Real Volume(CellLevel cl, TopologicalElement el, int k, int j, int i)`` | Generalized volume                                  |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| ``std::array<Real, 3> GetXmin()``                                           | Minimum coordinates of block, including ghost cells |
+-----------------------------------------------------------------------------+-----------------------------------------------------+
| ``std::array<int, 3> GetStartIndex()``                                      | Number of ghost cells                               |
+-----------------------------------------------------------------------------+-----------------------------------------------------+

Here, `dir` and `face` specify a direction and should be `X1DIR`, `X2DIR`, or `X3DIR`.  ``TopologicalElement`` is an enum class with elements ``CC``, ``F1``, ``F2``, ``F3``, ``E1``, ``E2``, ``E3``, ``NN``, corresponding to cells, faces, edges, and nodes, with appropriate numbers to indicate directions.  For Parthenon's restricted set of supported coordinate systems, functions that take a single integer index `idx` are understood to correspond with the appropriate dimension's index, i.e. `idx` -> `i` for `dir = X1DIR`, `idx` -> `j` for `dir = X2DIR`, and `idx` -> `k` for `dir = X3DIR`.


Experimental physical vertex coordinates
----------------------------------------

Build with ``-DPARTHENON_ENABLE_PHYSICAL_COORDINATES=ON`` and set
``physical_coordinates = true`` in ``<parthenon/mesh>`` to enroll the node-centered
``px`` field. Its three components store Cartesian physical positions. The initial
positions come from the configured Cartesian, cylindrical, or spherical chart. The
field is initialized when each block is created and is shared across integration
stages. An HDF5 checkpoint of an enabled mesh includes ``px``.

In a block callback, include ``coordinates/physical_coordinates.hpp`` and obtain a
device-accessible view with ``parthenon::geometry::GetPhysicalCoordinates(*pmb)``.
The view reads vertices by ``(k, j, i)``, and ``Cell<Dim>(k, j, i)`` measures
the current vertices using the simplex decomposition. Geometry measures are length
in 1D, area in 2D, and volume in 3D. Existing coordinate accessors continue to
use the analytic coordinate object.

``PhysicalCoordinatesView::Face<Dim>`` returns a face's measure, centroid, and
outward integrated area vector. In 2D that vector is the incident simplex's
outward conormal scaled by edge length. ``Edge`` returns the length and midpoint
along a logical direction from the supplied node. Solver kernels can call
``Update::PhysicalFluxDivHelper<Dim>`` with fluxes averaged per unit physical
face measure and oriented in the positive logical direction.

Set ``Metadata::PhysicalFlux`` on a cell-centered field with ``WithFluxes`` to
use physical measures in the standard flux-divergence and flux-correction
tasks when ``px`` is enabled. Flux correction averages the fine flux densities
by the physical measures of the shared subfaces.

With ``parthenon/mesh/multigrid = true``, Parthenon copies coincident vertices
from each finer grid and exchanges geometry halos on the resulting coarse grids.
This covers both in-block coarsening and coarsening across AMR blocks. Coarse
cell, face, and edge measures come from the coarse vertices, so they describe
the coarse mesh even when it approximates a curved fine surface. On grids with
odd block cell counts, Parthenon extrapolates geometry halos at coarse/fine
interfaces from each block's current vertices. The hierarchy
refreshes after initialization, AMR, and a successful rezone. Call
``Mesh::CommunicatePhysicalCoordinates()`` before solving after direct edits to
``px``.

In a matrix-free solver's ``Ax`` and ``SetDiagonal`` implementations, use
``geometry::PackPhysicalCoordinates(*md)`` to access the geometry of the current
level in the same block order as the variable packs. The equations define the
physical discretization and its boundary conditions. For a finite-volume
operator, the application computes the face flux densities and Parthenon can
apply the physical face measures and cell volumes through ``PhysicalFlux``.

``PhysicalPoint<Dim>`` maps unit-cell coordinates to Cartesian positions.
``LogicalPoint<Dim>`` inverts that map for a point in a candidate cell.
``Swarm::GetPhysicalParticleLocator()`` provides a device-side lookup for Cartesian
particle positions within the swarm's current block. Pass the particle's previous
cell as a hint to avoid searching the block. Use this lookup in custom kernels
that take Cartesian positions. ``SwarmDeviceContext::Xtoijk`` takes logical
coordinates.

Set ``Metadata::PhysicalParticles`` on a swarm to store its ``x``, ``y``, and
``z`` positions in Cartesian physical space. The standard swarm tasks use the
current simplex mesh for cell sorting, neighbor migration, and assignment to
AMR daughter blocks. Periodic migration applies the mesh's physical image to
the position. Built-in outflow recognizes points in the extrapolated physical
boundary halo. Custom swarm callbacks receive Cartesian positions. As with
ordinary swarm migration, the endpoint must lie in the current block, a
neighbor, or the supported boundary halo. Applications can migrate across
multiple blocks by substepping the particle update.

The remote neighbor geometry refreshes after mesh initialization, AMR and load
balancing, and a successful ``RezoneMesh``. Applications that edit ``px``
directly should call ``Mesh::CommunicatePhysicalCoordinates()`` collectively
before migrating particles. A rezone updates the mesh around the particles,
so run the usual swarm communication tasks to assign particles to their new
owners before sorting or depositing on the updated mesh.

Physical vertices can be carried through static and adaptive refinement on aligned
blocks. A refined block inherits the parent simplex map, and derefinement injects
coincident vertices. Derefinement allows tangential motion of hanging vertices
within an unchanged planar face or straight edge. It is deferred when removing
a hanging vertex would change the represented surface. The geometry exchange
synchronizes shared vertices and fills
coarse/fine ghosts before the derived-field update. Static refined meshes start
from the root-level chart sampled through the same simplex map. Refined-cell
geometry uses the inherited fan centers to preserve the parent's shape under
successive subdivisions. Physical ghost vertices extend the interior geometry
linearly. Periodic exchanges apply the chart's translation or angular rotation
to keep ghost vertices in the receiving block's physical frame.

For cell-centered AMR fields, select one policy. ``RemapExtensive`` distributes
an integral by child volume on refinement and sums the child integrals on
derefinement. ``RemapVolumeWeighted`` and ``RemapDensity`` restrict by physical
cell volume. ``RemapMassWeighted`` restricts by child mass using the single scalar
field tagged ``RemapDensity``. Intensive fields and density use piecewise constant
prolongation. A mass-weighted field with ``FillGhost`` requires ``FillGhost`` on
the density in the same stage. These transfers use the inherited geometry on
coarse/fine interfaces. A ``Fine`` cell field can carry extensive corner integrals
through remeshing with ``RemapExtensive`` and no ``FillGhost``.

Nodal fields use the same extensive, volume-weighted, and mass-weighted policies.
AMR distributes each node's quantity into the incident Fine corners, transfers
the corner integrals, and sums the results at coincident nodes on the new mesh.
Intensive values are normalized with the new nodal volume or mass. A nodal
mass-weighted field uses the tagged cell density and carries the corner masses
through AMR and restart. The tagged density is synchronized with the transferred
corner masses. Multigrid geometry is pending.

To rezone vertices inside a leaf block, include ``mesh/mesh_rezone.hpp`` and pass the current
``MeshBlockData`` and a separate copy of ``px`` with the proposed positions to
``parthenon::geometry::RezoneBlockInterior``. Keep the block's boundary and ghost
vertices fixed. The call commits the new coordinates and tagged cell fields
together. A rejected geometry or excessive donor outflow returns ``false``.
Use the normal field boundary exchange before consuming the remapped ghosts.
In 1D and 2D the vertices move within their original line or plane.

Use ``parthenon::geometry::RezoneMesh`` to move vertices across aligned block
interfaces, including coarse/fine interfaces. Call it on every rank with
proposals in local ``mesh.block_list`` order and the name of the field stage to
remap. Coincident coarse/fine proposals must agree. When a coarse surface
moves, Parthenon projects the proposed hanging vertices onto its inherited
simplex subdivision. The old surface must already match that subdivision.
Hanging vertices can
slide along an unchanged planar face or straight edge. Fine subfaces supply
the swept volumes and donor contributions on both sides of the interface.
This call updates geometry ghosts across
interior interfaces. Hold physical and periodic boundary vertices fixed.
The entire mesh commits only after every rank accepts the proposal.

For rezoning after each time step, an application can call ``RezoneMesh`` from
``ApplicationInput::PostStepMeshUserWorkInLoop``. The callback runs after the
driver's step tasks complete and before the next AMR pass. Compute end-of-step
positions at ``tm.time + tm.dt``. Use the committed geometry when computing field
boundary values, derived quantities, and timestep estimates for the next step.

Tag a stored cell integral with ``Metadata::RemapExtensive`` and a volume average
with ``Metadata::RemapVolumeWeighted``. To remap a mass average, use
``Metadata::RemapMassWeighted`` and tag a scalar mass density in the same
state with ``Metadata::RemapDensity``. The mass average uses the same donor mass
as the density update. A cell with zero remapped mass receives a mass average
of zero.

``RezoneMesh`` also accepts dense, base-resolution ``Metadata::Node`` fields
with these remap policies. When a nodal field participates, the remap uses the
Fine layout to divide each hexahedron into eight corner cells that partition the
parent's simplex geometry. A nodal control volume is the union of its incident
corner cells. The remap transports corner integrals, adds contributions from
every incident block, then normalizes intensive fields by the new nodal volume
or mass. Cell fields in the same stage use the same corner sweeps.

For a mass-weighted nodal field, the mesh stores the transported corner masses
in a restart field. The next remap uses those masses for the nodal weights and
rescales each cell's corner masses to its current density if the physics update
changed the cell mass. An older restart without corner masses starts with the
cell density distributed uniformly over its corners. A node with zero remapped
mass receives a mass average of zero.
