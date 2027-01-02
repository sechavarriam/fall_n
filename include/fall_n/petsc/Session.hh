// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::Session`, the PETSc session of a program: it initializes PETSc on construction
/// and finalizes it on destruction, so that a program opens and closes PETSc with one
/// declaration at the start of `main`.

#include <fall_n/petsc/check.hh>
#include <fall_n/util/log.hh>

#include <petscsys.h>

namespace fall_n::petsc {

/// The PETSc session of a program.
///
/// The constructor calls PetscInitialize and the destructor PetscFinalize. PETSc also starts
/// and stops MPI when it finds MPI not yet started. Declare the session first in `main` and
/// keep every object that owns a PETSc handle (Domain, Model, the analyses, the owned
/// handles of `petsc`) in a scope that ends before the session does: their destructors call
/// PETSc destroy functions, which must run before PetscFinalize.
/// \code
/// int main(int argc, char** argv) {
///     fall_n::petsc::Session session{argc, argv};
///     {
///         // domain, model, analysis ...
///     }
/// }
/// \endcode
///
/// A session constructed while PETSc is already running (for example inside a test
/// executable whose `main` started PETSc) owns nothing: it neither initializes nor
/// finalizes. Only the session that started PETSc finalizes it.
///
/// On several ranks the session that starts PETSc raises `util::set_floor` to warnings on every
/// rank but the first, so the progress of the analyses is told once.
///
/// A session is neither copyable nor movable.
class Session {
public:
    /// Starts PETSc with the command line of the program, so that PETSc options given there
    /// (for example `-snes_monitor` or `-ksp_type gmres`) take effect.
    /// \param argc  Argument count of `main`; PETSc may remove the options it reads.
    /// \param argv  Argument vector of `main`; PETSc may remove the options it reads.
    /// \param help  Text that PETSc prints for `-help`, or nullptr.
    /// \throws petsc::Error when PetscInitialize fails.
    Session(int& argc, char**& argv, const char* help = nullptr)
    {
        if (!running()) {
            FALL_N_PETSC_CHECK(PetscInitialize(&argc, &argv, nullptr, help));
            owner_ = true;
            quiet_ranks();
        }
    }

    /// Starts PETSc without command-line arguments: the options database holds only what
    /// the program sets itself.
    /// \throws petsc::Error when PetscInitializeNoArguments fails.
    Session()
    {
        if (!running()) {
            FALL_N_PETSC_CHECK(PetscInitializeNoArguments());
            owner_ = true;
            quiet_ranks();
        }
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;

    /// Finalizes PETSc when this session started it. A failure of PetscFinalize is not
    /// reported, because a destructor cannot throw.
    ~Session()
    {
        if (owner_) {
            static_cast<void>(PetscFinalize());
        }
    }

    /// True when this session started PETSc and finalizes it on destruction.
    [[nodiscard]] bool owns_petsc() const noexcept { return owner_; }

    /// True while PETSc is initialized and not yet finalized, whoever started it; false also
    /// when PetscInitialized or PetscFinalized fails.
    [[nodiscard]] static bool running() noexcept
    {
        PetscBool initialized = PETSC_FALSE;
        PetscBool finalized = PETSC_FALSE;
        if (PetscInitialized(&initialized) != PETSC_SUCCESS ||
            PetscFinalized(&finalized) != PETSC_SUCCESS) {
            return false;
        }
        return initialized == PETSC_TRUE && finalized == PETSC_FALSE;
    }

private:
    /// Leaves the progress messages of the library to rank 0. The warnings and the errors of
    /// every rank still pass.
    static void quiet_ranks()
    {
        int rank = 0;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        if (rank != 0) {
            util::set_floor(util::Level::warning);
        }
    }

    bool owner_{false}; ///< This session started PETSc.
};

} // namespace fall_n::petsc
