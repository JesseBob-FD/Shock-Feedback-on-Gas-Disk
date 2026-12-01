//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file shock_disk-byZJB.cpp
//! \brief Problem generator: spherical blast impacting a Keplerian disk in spherical coords.
//!
//! This combines the Keplerian disk setup (disk.cpp) with a spherical blast (blast.cpp).
//! Features:
//! - Coordinates: spherical_polar only (checked at startup).
//! - Disk: power-law radial profiles with vertical hydrostatic stratification as in disk.cpp.
//! - Blast: over-pressured/over-dense sphere of radius `blast_radius` with optional ramp
//!          thickness `ramp`; default blast_radius equals the inner radial boundary.
//! - Magnetic field: uniform Cartesian B (magnitude b0, direction by angles theta_B, phi_B)
//!                   projected onto spherical face fields; magnetic energy added to E.
//! - User boundaries: disk-style ghost-zone refill (if mesh BCs set to `user`).

// C headers

// C++ headers
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../orbital_advection/orbital_advection.hpp"
#include "../parameter_input.hpp"

// AMR refinement threshold (same role as in blast.cpp)
Real threshold = 0.0;

namespace {
// disk parameters
Real gm0, r0, rho0, dslope, p0_over_r0, pslope, gamma_gas;
Real dfloor;
Real Omega0;
Real rad_floor;  // floor for cylindrical radius to avoid singularity near axis
// blast parameters
Real blast_radius, ramp, prat, drat;
// magnetic parameters (orientation given by polar angle from +z and azimuthal angle)
Real b0 = 0.0, theta_B = 0.0, phi_B = 0.0;
// center of blast (renamed to avoid clash with math y0)
Real x_ctr = 0.0, y_ctr = 0.0, z_ctr = 0.0;

// transform to cylindrical coordinates
void GetCylCoord(Coordinates *pco, Real &rad, Real &phi, Real &z, int i, int j, int k) {
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    rad = pco->x1v(i);
    phi = pco->x2v(j);
    z   = pco->x3v(k);
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    rad = std::abs(pco->x1v(i) * std::sin(pco->x2v(j)));
    phi = pco->x3v(k);
    z   = pco->x1v(i) * std::cos(pco->x2v(j));
  }
}

// pressure/density profile
Real PoverR(const Real rad, const Real /*phi*/, const Real /*z*/) {
  Real rs = std::max(rad, rad_floor);
  return p0_over_r0 * std::pow(rs / r0, pslope);
}

Real DenProfileCyl(const Real rad, const Real phi, const Real z) {
  Real rs = std::max(rad, rad_floor);
  Real p_over_r = PoverR(rs, phi, z);
  Real denmid = rho0 * std::pow(rs / r0, dslope);
  Real dentem =
      denmid * std::exp(gm0 / p_over_r * (1.0 / std::sqrt(SQR(rs) + SQR(z)) - 1.0 / rs));
  return std::max(dentem, dfloor);
}

Real VelProfileCyl(const Real rad, const Real phi, const Real z) {
  Real rs = std::max(rad, rad_floor);
  Real p_over_r = PoverR(rs, phi, z);
  Real vel = (dslope + pslope) * p_over_r / (gm0 / rs) + (1.0 + pslope)
             - pslope * rs / std::sqrt(rs * rs + z * z);
  vel = std::sqrt(gm0 / rs) * std::sqrt(vel) - rs * Omega0;
  return vel;
}

// Uniform magnetic vector in Cartesian space
void UniformBCartesian(Real &bx, Real &by, Real &bz) {
  bx = b0 * std::sin(theta_B) * std::cos(phi_B);
  by = b0 * std::sin(theta_B) * std::sin(phi_B);
  bz = b0 * std::cos(theta_B);
}
}  // namespace

// Forward declarations of user BCs
void DiskInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskInnerX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskInnerX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh);
int RefinementCondition(MeshBlock *pmb);

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//! \brief Read problem parameters and enroll boundary functions.
//========================================================================================

void Mesh::InitUserMeshData(ParameterInput *pin) {
  if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") != 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in shock_disk-byZJB.cpp" << std::endl
        << "This pgen requires spherical_polar coordinates." << std::endl;
    ATHENA_ERROR(msg);
  }

  gm0 = pin->GetOrAddReal("problem", "GM", 1.0);
  r0 = pin->GetOrAddReal("problem", "r0", 1.0);
  rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  dslope = pin->GetOrAddReal("problem", "dslope", 0.0);
  p0_over_r0 = pin->GetOrAddReal("problem", "p0_over_r0", 1.0e-3);
  pslope = pin->GetOrAddReal("problem", "pslope", 0.0);
  gamma_gas = pin->GetReal("hydro", "gamma");
  dfloor =
      pin->GetOrAddReal("hydro", "dfloor", 1024.0 * std::numeric_limits<float>::min());
  Omega0 = pin->GetOrAddReal("orbital_advection", "Omega0", 0.0);
  rad_floor = pin->GetOrAddReal("problem", "rad_floor", 0.05);

  // blast parameters
  blast_radius = pin->GetOrAddReal("problem", "blast_radius", mesh_size.x1min);
  ramp = pin->GetOrAddReal("problem", "ramp", 0.0);
  prat = pin->GetOrAddReal("problem", "prat", 10.0);
  drat = pin->GetOrAddReal("problem", "drat", 1.0);
  // blast center in Cartesian coordinates
  x_ctr = pin->GetOrAddReal("problem", "x1_0", 0.0);
  y_ctr = pin->GetOrAddReal("problem", "x2_0", 0.0);
  z_ctr = pin->GetOrAddReal("problem", "x3_0", 0.0);

  if (adaptive) {
    EnrollUserRefinementCondition(RefinementCondition);
    threshold = pin->GetOrAddReal("problem", "thr", 0.0);
  }

  if (MAGNETIC_FIELDS_ENABLED) {
    b0 = pin->GetOrAddReal("problem", "b0", 0.0);
    theta_B = (PI / 180.0) * pin->GetOrAddReal("problem", "theta_B", 0.0);
    phi_B = (PI / 180.0) * pin->GetOrAddReal("problem", "phi_B", 0.0);
  }

  // enroll user-defined boundary condition (disk-style)
  if (mesh_bcs[BoundaryFace::inner_x1] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, DiskInnerX1);
  }
  if (mesh_bcs[BoundaryFace::outer_x1] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, DiskOuterX1);
  }
  if (mesh_bcs[BoundaryFace::inner_x2] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x2, DiskInnerX2);
  }
  if (mesh_bcs[BoundaryFace::outer_x2] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x2, DiskOuterX2);
  }
  if (mesh_bcs[BoundaryFace::inner_x3] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x3, DiskInnerX3);
  }
  if (mesh_bcs[BoundaryFace::outer_x3] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x3, DiskOuterX3);
  }
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//! \brief Initialize Keplerian disk with embedded spherical blast and uniform B-field.
//========================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  (void)pin;
  Real gm1 = gamma_gas - 1.0;
  Real bx0, by0, bz0;
  UniformBCartesian(bx0, by0, bz0);
  OrbitalVelocityFunc &vK = porb->OrbitalVelocity;

  Real rin = blast_radius - ramp;
  if (rin < 0.0) rin = 0.0;
  // uniform (angle-independent) blast increments
  Real blast_rho_add = drat * rho0;
  Real blast_pres_add = prat * p0_over_r0 * rho0;

  // Hydrodynamic state
  for (int k = ks; k <= ke; ++k) {  // x3 index -> phi
    Real phi = pcoord->x3v(k);
    for (int j = js; j <= je; ++j) {  // x2 index -> theta
      Real theta = pcoord->x2v(j);
      for (int i = is; i <= ie; ++i) {  // x1 index -> radius
        Real r = pcoord->x1v(i);
        Real rad_cyl, phi_cyl, z;
        GetCylCoord(pcoord, rad_cyl, phi_cyl, z, i, j, k);
        Real rho = DenProfileCyl(rad_cyl, phi_cyl, z);
        Real poverr = PoverR(rad_cyl, phi_cyl, z);
        Real pres = poverr * rho;

        // Cartesian position and distance to blast center
        Real x = r * std::sin(theta) * std::cos(phi);
        Real y = r * std::sin(theta) * std::sin(phi);
        Real zcart = r * std::cos(theta);
        Real rad_ctr = std::sqrt(SQR(x - x_ctr) + SQR(y - y_ctr) + SQR(zcart - z_ctr));

        // spherical blast scaling (center can be offset); add uniform perturbation
        if (rad_ctr < blast_radius) {
          Real w = 1.0;
          if (rad_ctr <= rin) {
            w = 1.0;
            rho += w * blast_rho_add;
            pres += w * blast_pres_add;
          } else {
            Real f = (rad_ctr - rin) / (blast_radius - rin);
            w = 1.0 - f;
            Real log_add_rho = w * std::log(blast_rho_add) + f * std::log(rho0);
            Real log_add_pres = w * std::log(blast_pres_add) + f * std::log(p0_over_r0 * rho0);
            rho += std::exp(log_add_rho) - rho0;
            pres += std::exp(log_add_pres) - poverr * rho;
          }

        }

        Real vel = VelProfileCyl(rad_cyl, phi_cyl, z);
        if (porb->orbital_advection_defined) {
          vel -= vK(porb, r, theta, phi);
        }

        phydro->u(IDN, k, j, i) = rho;
        phydro->u(IM1, k, j, i) = 0.0;
        phydro->u(IM2, k, j, i) = 0.0;
        phydro->u(IM3, k, j, i) = rho * vel;  // azimuthal momentum

        if (NON_BAROTROPIC_EOS) {
          Real kin = 0.5 *
              (SQR(phydro->u(IM1, k, j, i)) + SQR(phydro->u(IM2, k, j, i)) +
               SQR(phydro->u(IM3, k, j, i))) / rho;
          phydro->u(IEN, k, j, i) = pres / gm1 + kin;
        }
      }
    }
  }

  // Magnetic field: uniform Cartesian vector projected onto spherical faces
  if (MAGNETIC_FIELDS_ENABLED && b0 != 0.0) {
    // radial faces (x1)
    for (int k = ks; k <= ke; ++k) {
      Real phi = pcoord->x3v(k);
      Real sin_ph = std::sin(phi);
      Real cos_ph = std::cos(phi);
      for (int j = js; j <= je; ++j) {
        Real theta = pcoord->x2v(j);
        Real sin_th = std::sin(theta);
        Real cos_th = std::cos(theta);
        for (int i = is; i <= ie + 1; ++i) {
          Real bx = bx0, by = by0, bz = bz0;
          pfield->b.x1f(k, j, i) =
              bx * sin_th * cos_ph + by * sin_th * sin_ph + bz * cos_th;
        }
      }
    }

    // theta faces (x2)
    for (int k = ks; k <= ke; ++k) {
      Real phi = pcoord->x3v(k);
      Real sin_ph = std::sin(phi);
      Real cos_ph = std::cos(phi);
      for (int j = js; j <= je + 1; ++j) {
        Real theta = pcoord->x2f(j);
        Real sin_th = std::sin(theta);
        Real cos_th = std::cos(theta);
        for (int i = is; i <= ie; ++i) {
          Real bx = bx0, by = by0, bz = bz0;
          pfield->b.x2f(k, j, i) =
              bx * cos_th * cos_ph + by * cos_th * sin_ph - bz * sin_th;
        }
      }
    }

    // phi faces (x3)
    for (int k = ks; k <= ke + 1; ++k) {
      Real phi = pcoord->x3f(k);
      Real sin_ph = std::sin(phi);
      Real cos_ph = std::cos(phi);
      for (int j = js; j <= je; ++j) {
        Real bx = bx0, by = by0, bz = bz0;
        (void)bz;  // suppress unused warning if not needed
        for (int i = is; i <= ie; ++i) {
          (void)pcoord->x1v(i);
          (void)pcoord->x2v(j);
          pfield->b.x3f(k, j, i) = -bx * sin_ph + by * cos_ph;
        }
      }
    }

    // cell-centered B and magnetic energy
    pfield->CalculateCellCenteredField(pfield->b, pfield->bcc, pcoord,
                                       is, ie, js, je, ks, ke);
    if (NON_BAROTROPIC_EOS) {
      for (int k = ks; k <= ke; ++k) {
        for (int j = js; j <= je; ++j) {
          for (int i = is; i <= ie; ++i) {
            Real bcc2 = SQR(pfield->bcc(IB1, k, j, i)) +
                        SQR(pfield->bcc(IB2, k, j, i)) +
                        SQR(pfield->bcc(IB3, k, j, i));
            phydro->u(IEN, k, j, i) += 0.5 * bcc2;
          }
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: set ghost zones to initial disk profile
//----------------------------------------------------------------------------------------

void DiskInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = 1; i <= ngh; ++i) {
        GetCylCoord(pco, rad, phi, z, il - i, j, k);
        prim(IDN, k, j, il - i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(il - i), pco->x2v(j), pco->x3v(k));
        prim(IM1, k, j, il - i) = 0.0;
        prim(IM2, k, j, il - i) = 0.0;
        prim(IM3, k, j, il - i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, k, j, il - i) = PoverR(rad, phi, z) * prim(IDN, k, j, il - i);
      }
    }
  }
}

void DiskOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = 1; i <= ngh; ++i) {
        GetCylCoord(pco, rad, phi, z, iu + i, j, k);
        prim(IDN, k, j, iu + i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(iu + i), pco->x2v(j), pco->x3v(k));
        prim(IM1, k, j, iu + i) = 0.0;
        prim(IM2, k, j, iu + i) = 0.0;
        prim(IM3, k, j, iu + i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, k, j, iu + i) = PoverR(rad, phi, z) * prim(IDN, k, j, iu + i);
      }
    }
  }
}

void DiskInnerX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = kl; k <= ku; ++k) {
    for (int j = 1; j <= ngh; ++j) {
      for (int i = il; i <= iu; ++i) {
        GetCylCoord(pco, rad, phi, z, i, jl - j, k);
        prim(IDN, k, jl - j, i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(jl - j), pco->x3v(k));
        prim(IM1, k, jl - j, i) = 0.0;
        prim(IM2, k, jl - j, i) = 0.0;
        prim(IM3, k, jl - j, i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, k, jl - j, i) = PoverR(rad, phi, z) * prim(IDN, k, jl - j, i);
      }
    }
  }
}

void DiskOuterX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = kl; k <= ku; ++k) {
    for (int j = 1; j <= ngh; ++j) {
      for (int i = il; i <= iu; ++i) {
        GetCylCoord(pco, rad, phi, z, i, ju + j, k);
        prim(IDN, k, ju + j, i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(ju + j), pco->x3v(k));
        prim(IM1, k, ju + j, i) = 0.0;
        prim(IM2, k, ju + j, i) = 0.0;
        prim(IM3, k, ju + j, i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, k, ju + j, i) = PoverR(rad, phi, z) * prim(IDN, k, ju + j, i);
      }
    }
  }
}

void DiskInnerX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = 1; k <= ngh; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        GetCylCoord(pco, rad, phi, z, i, j, kl - k);
        prim(IDN, kl - k, j, i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(kl - k));
        prim(IM1, kl - k, j, i) = 0.0;
        prim(IM2, kl - k, j, i) = 0.0;
        prim(IM3, kl - k, j, i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, kl - k, j, i) = PoverR(rad, phi, z) * prim(IDN, kl - k, j, i);
      }
    }
  }
}

void DiskOuterX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  (void)b; (void)time; (void)dt;
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  for (int k = 1; k <= ngh; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        GetCylCoord(pco, rad, phi, z, i, j, ku + k);
        prim(IDN, ku + k, j, i) = DenProfileCyl(rad, phi, z);
        vel = VelProfileCyl(rad, phi, z);
        if (pmb->porb->orbital_advection_defined)
          vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(ku + k));
        prim(IM1, ku + k, j, i) = 0.0;
        prim(IM2, ku + k, j, i) = 0.0;
        prim(IM3, ku + k, j, i) = vel;
        if (NON_BAROTROPIC_EOS)
          prim(IEN, ku + k, j, i) = PoverR(rad, phi, z) * prim(IDN, ku + k, j, i);
      }
    }
  }
}

//========================================================================================
//! \fn void Mesh::UserWorkAfterLoop(ParameterInput *pin)
//! \brief Optional end-of-run diagnostic: measure blast shape deformation
//========================================================================================

void Mesh::UserWorkAfterLoop(ParameterInput *pin) {
  if (!pin->GetOrAddBoolean("problem", "compute_error", false)) return;
  MeshBlock *pmb = my_blocks(0);

  int is = pmb->is, ie = pmb->ie;
  int js = pmb->js, je = pmb->je;
  int ks = pmb->ks, ke = pmb->ke;
  AthenaArray<Real> pr;
  pr.InitWithShallowSlice(pmb->phydro->w, 4, IPR, 1);

  // blast center in Cartesian coordinates from input
  Real x1_0 = pin->GetOrAddReal("problem", "x1_0", 0.0);
  Real x2_0 = pin->GetOrAddReal("problem", "x2_0", 0.0);
  Real x3_0 = pin->GetOrAddReal("problem", "x3_0", 0.0);
  Real cx, cy, cz;
  if (std::strcmp(COORDINATE_SYSTEM, "cartesian") == 0) {
    cx = x1_0; cy = x2_0; cz = x3_0;
  } else if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    cx = x1_0 * std::cos(x2_0);
    cy = x1_0 * std::sin(x2_0);
    cz = x3_0;
  } else {  // spherical_polar
    cx = x1_0 * std::sin(x2_0) * std::cos(x3_0);
    cy = x1_0 * std::sin(x2_0) * std::sin(x3_0);
    cz = x1_0 * std::cos(x2_0);
  }

  // indices near center
  int ic, jc, kc;
  for (ic = is; ic <= ie; ic++) if (pmb->pcoord->x1f(ic) > x1_0) break; ic--;
  for (jc = js; jc <= je; jc++) if (pmb->pcoord->x2f(jc) > x2_0) break; jc--;
  for (kc = ks; kc <= ke; kc++) if (pmb->pcoord->x3f(kc) > x3_0) break; kc--;

  Real rmax = 0.0, rmin = 1.0e30, rave = 0.0;
  int nr = 0;
  for (int o = 0; o <= 6; ++o) {
    int ios = 0, jos = 0, kos = 0;
    if (o == 1) ios = -10;
    else if (o == 2) ios = 10;
    else if (o == 3) jos = -10;
    else if (o == 4) jos = 10;
    else if (o == 5) kos = -10;
    else if (o == 6) kos = 10;
    for (int d = 0; d < 6; ++d) {
      Real pmax = 0.0;
      int imax(0), jmax(0), kmax(0);
      if (d == 0) {
        if (ios != 0) continue;
        jmax = jc + jos; kmax = kc + kos;
        for (int i = ic; i >= is; --i) {
          if (pr(kmax, jmax, i) > pmax) { pmax = pr(kmax, jmax, i); imax = i; }
        }
      } else if (d == 1) {
        if (ios != 0) continue;
        jmax = jc + jos; kmax = kc + kos;
        for (int i = ic; i <= ie; ++i) {
          if (pr(kmax, jmax, i) > pmax) { pmax = pr(kmax, jmax, i); imax = i; }
        }
      } else if (d == 2) {
        if (jos != 0) continue;
        imax = ic + ios; kmax = kc + kos;
        for (int j = jc; j >= js; --j) {
          if (pr(kmax, j, imax) > pmax) { pmax = pr(kmax, j, imax); jmax = j; }
        }
      } else if (d == 3) {
        if (jos != 0) continue;
        imax = ic + ios; kmax = kc + kos;
        for (int j = jc; j <= je; ++j) {
          if (pr(kmax, j, imax) > pmax) { pmax = pr(kmax, j, imax); jmax = j; }
        }
      } else if (d == 4) {
        if (kos != 0) continue;
        imax = ic + ios; jmax = jc + jos;
        for (int k = kc; k >= ks; --k) {
          if (pr(k, jmax, imax) > pmax) { pmax = pr(k, jmax, imax); kmax = k; }
        }
      } else {  // d == 5
        if (kos != 0) continue;
        imax = ic + ios; jmax = jc + jos;
        for (int k = kc; k <= ke; ++k) {
          if (pr(k, jmax, imax) > pmax) { pmax = pr(k, jmax, imax); kmax = k; }
        }
      }

      Real x1m = pmb->pcoord->x1v(imax);
      Real x2m = pmb->pcoord->x2v(jmax);
      Real x3m = pmb->pcoord->x3v(kmax);
      Real xm, ym, zm;
      if (std::strcmp(COORDINATE_SYSTEM, "cartesian") == 0) {
        xm = x1m; ym = x2m; zm = x3m;
      } else if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
        xm = x1m * std::cos(x2m); ym = x1m * std::sin(x2m); zm = x3m;
      } else {  // spherical_polar
        xm = x1m * std::sin(x2m) * std::cos(x3m);
        ym = x1m * std::sin(x2m) * std::sin(x3m);
        zm = x1m * std::cos(x2m);
      }
      Real rad = std::sqrt(SQR(xm - cx) + SQR(ym - cy) + SQR(zm - cz));
      rmax = std::max(rmax, rad);
      rmin = std::min(rmin, rad);
      rave += rad;
      nr++;
    }
  }
  rave /= static_cast<Real>(nr);

  // characteristic grid spacing at center
  Real x1c = pmb->pcoord->x1v(ic);
  Real dx1c = pmb->pcoord->dx1f(ic);
  Real x2c = pmb->pcoord->x2v(jc);
  Real dx2c = pmb->pcoord->dx2f(jc);
  Real dx3c = pmb->pcoord->dx3f(kc);
  Real dr_max;
  if (std::strcmp(COORDINATE_SYSTEM, "cartesian") == 0) {
    dr_max = std::max(std::max(dx1c, dx2c), dx3c);
  } else if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    dr_max = std::max(std::max(dx1c, x1c * dx2c), dx3c);
  } else {  // spherical_polar
    dr_max = std::max(std::max(dx1c, x1c * dx2c), x1c * std::sin(x2c) * dx3c);
  }
  Real deform = (rmax - rmin) / dr_max;

  if (Globals::my_rank == 0) {
    std::string fname("blastwave-shape.dat");
    std::stringstream msg;
    FILE *pfile;
    if ((pfile = std::fopen(fname.c_str(), "r")) != nullptr) {
      if ((pfile = std::freopen(fname.c_str(), "a", pfile)) == nullptr) {
        msg << "### FATAL ERROR in function [Mesh::UserWorkAfterLoop]"
            << std::endl << "Blast shape output file could not be opened" << std::endl;
        ATHENA_ERROR(msg);
      }
    } else {
      if ((pfile = std::fopen(fname.c_str(), "w")) == nullptr) {
        msg << "### FATAL ERROR in function [Mesh::UserWorkAfterLoop]"
            << std::endl << "Blast shape output file could not be opened" << std::endl;
        ATHENA_ERROR(msg);
      }
    }
    std::fprintf(pfile, "# Offset blast wave test in %s coordinates:\n", COORDINATE_SYSTEM);
    std::fprintf(pfile, "# Rmax       Rmin       Rave        Deformation\n");
    std::fprintf(pfile, "%e  %e  %e  %e \n", rmax, rmin, rave, deform);
    std::fclose(pfile);
  }
}

//========================================================================================
//! refinement condition: check the maximum pressure gradient (same as blast.cpp)
//========================================================================================

int RefinementCondition(MeshBlock *pmb) {
  AthenaArray<Real> &w = pmb->phydro->w;
  Real maxeps = 0.0;
  if (pmb->pmy_mesh->f3) {
    for (int k = pmb->ks - 1; k <= pmb->ke + 1; k++) {
      for (int j = pmb->js - 1; j <= pmb->je + 1; j++) {
        for (int i = pmb->is - 1; i <= pmb->ie + 1; i++) {
          Real eps = std::sqrt(SQR(0.5 * (w(IPR, k, j, i + 1) - w(IPR, k, j, i - 1))) +
                               SQR(0.5 * (w(IPR, k, j + 1, i) - w(IPR, k, j - 1, i))) +
                               SQR(0.5 * (w(IPR, k + 1, j, i) - w(IPR, k - 1, j, i)))) /
                      w(IPR, k, j, i);
          maxeps = std::max(maxeps, eps);
        }
      }
    }
  } else if (pmb->pmy_mesh->f2) {
    int k = pmb->ks;
    for (int j = pmb->js - 1; j <= pmb->je + 1; j++) {
      for (int i = pmb->is - 1; i <= pmb->ie + 1; i++) {
        Real eps = std::sqrt(SQR(0.5 * (w(IPR, k, j, i + 1) - w(IPR, k, j, i - 1))) +
                             SQR(0.5 * (w(IPR, k, j + 1, i) - w(IPR, k, j - 1, i)))) /
                    w(IPR, k, j, i);
        maxeps = std::max(maxeps, eps);
      }
    }
  } else {
    return 0;
  }

  if (maxeps > threshold) return 1;
  if (maxeps < 0.5 * threshold) return -1;
  return 0;
}
