// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::Sparsity`, the nonzero pattern of a square matrix of a DM, built from lists of
/// coupled degrees of freedom.

#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <petscdm.h>
#include <petscmat.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>

namespace fall_n::petsc {

/// Nonzero pattern of a square matrix over the unknowns of a DM.
///
/// Whoever writes a dense block into the matrix, a finite element or a coupling between two
/// bodies, lists the degrees of freedom of the block with couple(). The pattern is the union of
/// those blocks and of the diagonal. make_matrix() then creates a matrix with room for each
/// entry of it, so an assembly that stays inside the pattern allocates nothing.
///
/// DMCreateMatrix derives its pattern from the topology of the mesh instead: two unknowns are
/// coupled when their mesh points share a cell. The two patterns agree when each element
/// couples all the unknowns of its cell. The lists also hold a coupling between two cells, which
/// the topology does not show, and leave out the unknowns of a shared node that an element does
/// not use.
///
/// The pattern costs one index per listed unknown until it is destroyed, and building the rows
/// costs a time proportional to Σ n², with n the length of each list.
///
/// On several ranks each one lists the blocks that it writes, and make_matrix() passes the rows
/// of another rank to it, as an assembly does (MATPREALLOCATOR [PETScUsersManual2026]).
class Sparsity {
    DM dm_;                                 ///< DM of the unknowns; not owned
    ISLocalToGlobalMapping ltog_{nullptr};  ///< local-to-global map of the DM; not owned
    std::vector<PetscInt> unknowns_{};      ///< unknowns of all the blocks, one after the other
    std::vector<std::size_t> block_end_{0}; ///< end of each block in unknowns_, after a zero

    /// Compressed rows: the columns of row i are columns[begin[i] .. begin[i + 1]), sorted.
    struct Rows {
        std::vector<PetscInt> begin;   ///< start of each row, and the number of entries
        std::vector<PetscInt> columns; ///< column of each entry
    };

public:
    /// Pattern of a matrix over the unknowns of `dm`, with the diagonal alone.
    ///
    /// \param dm  DM with its section; borrowed, and it must outlive the pattern
    explicit Sparsity(DM dm) : dm_{dm}
    {
        FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(dm, &ltog_));
    }

    /// Couples every pair of the listed degrees of freedom, which adds a dense block.
    ///
    /// \param dofs  local indices of the DM, in any order. A constrained degree of freedom has no
    ///              row and is left out, and so is a negative index. One may appear twice.
    void couple(std::span<const PetscInt> dofs)
    {
        const std::size_t start = unknowns_.size();
        unknowns_.resize(start + dofs.size());
        const auto count = static_cast<PetscInt>(dofs.size());
        // The map gives a negative row for a constrained degree of freedom.
        FALL_N_PETSC_CHECK(
            ISLocalToGlobalMappingApply(ltog_, count, dofs.data(), unknowns_.data() + start));
        const auto first = unknowns_.begin() + static_cast<std::ptrdiff_t>(start);
        unknowns_.erase(std::remove_if(first, unknowns_.end(), [](PetscInt i) { return i < 0; }),
                        unknowns_.end());
        block_end_.push_back(unknowns_.size());
    }

    /// Matrix of the DM with this pattern, filled with zeros and assembled.
    ///
    /// Type, sizes, block size and local-to-global map are those of DMCreateMatrix, options
    /// included. An entry outside the pattern is accepted and costs an allocation when it is
    /// inserted. A type outside the AIJ family takes the pattern of the DM. Every rank of the DM
    /// makes the call.
    ///
    /// \return the matrix, owned by the caller
    /// \throws fall_n::Error of kind usage if the entries do not fit in PetscInt
    [[nodiscard]] OwnedMat make_matrix() const
    {
        OwnedMat out;
        FALL_N_PETSC_CHECK(DMSetMatrixPreallocateSkip(dm_, PETSC_TRUE));
        const PetscErrorCode status = DMCreateMatrix(dm_, out.ptr());
        FALL_N_PETSC_CHECK(DMSetMatrixPreallocateSkip(dm_, PETSC_FALSE));
        FALL_N_PETSC_CHECK(status);

        PetscBool is_seq = PETSC_FALSE;
        PetscBool is_mpi = PETSC_FALSE;
        const auto object = reinterpret_cast<PetscObject>(out.get());
        FALL_N_PETSC_CHECK(PetscObjectBaseTypeCompare(object, MATSEQAIJ, &is_seq));
        FALL_N_PETSC_CHECK(PetscObjectBaseTypeCompare(object, MATMPIAIJ, &is_mpi));
        if (is_seq) {
            PetscInt num_rows = 0;
            FALL_N_PETSC_CHECK(MatGetLocalSize(out, &num_rows, nullptr));
            const Rows rows = merge_blocks(static_cast<std::size_t>(num_rows));
            FALL_N_PETSC_CHECK(
                MatSeqAIJSetPreallocationCSR(out, rows.begin.data(), rows.columns.data(), nullptr));
            FALL_N_PETSC_CHECK(MatSetOption(out, MAT_NEW_NONZERO_LOCATION_ERR, PETSC_FALSE));
        } else if (is_mpi) {
            preallocate_ranks(out);
            FALL_N_PETSC_CHECK(MatSetOption(out, MAT_NEW_NONZERO_LOCATION_ERR, PETSC_FALSE));
        } else {
            out.reset();
            FALL_N_PETSC_CHECK(DMCreateMatrix(dm_, out.ptr()));
        }
        FALL_N_PETSC_CHECK(MatSetOption(out, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        return out;
    }

private:
    /// Gives a matrix on several ranks room for the blocks of all of them, filled with zeros.
    void preallocate_ranks(Mat matrix) const
    {
        PetscInt num_rows = 0;
        PetscInt first = 0;
        PetscInt last = 0;
        FALL_N_PETSC_CHECK(MatGetLocalSize(matrix, &num_rows, nullptr));
        FALL_N_PETSC_CHECK(MatGetOwnershipRange(matrix, &first, &last));

        OwnedMat counter; // counts the entries of each row and holds no value
        FALL_N_PETSC_CHECK(
            MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(matrix)), counter.ptr()));
        FALL_N_PETSC_CHECK(
            MatSetSizes(counter, num_rows, num_rows, PETSC_DETERMINE, PETSC_DETERMINE));
        FALL_N_PETSC_CHECK(MatSetType(counter, MATPREALLOCATOR));
        FALL_N_PETSC_CHECK(MatSetUp(counter));

        std::vector<PetscScalar> zeros;
        for (std::size_t b = 0; b + 1 < block_end_.size(); ++b) {
            const std::size_t size = block_end_[b + 1] - block_end_[b];
            const auto count = static_cast<PetscInt>(size);
            const PetscInt* const block = unknowns_.data() + block_end_[b];
            zeros.resize(std::max(zeros.size(), size * size), 0.0);
            FALL_N_PETSC_CHECK(
                MatSetValues(counter, count, block, count, block, zeros.data(), INSERT_VALUES));
        }
        for (PetscInt i = first; i < last; ++i) {
            FALL_N_PETSC_CHECK(MatSetValue(counter, i, i, 0.0, INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(MatAssemblyBegin(counter, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(counter, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatPreallocatorPreallocate(counter, PETSC_TRUE, matrix));
    }

    /// Merges the blocks into rows of distinct sorted columns.
    [[nodiscard]] Rows merge_blocks(std::size_t num_rows) const
    {
        // The blocks of each row, in compressed form.
        std::vector<std::size_t> start(num_rows + 1, 0);
        for (const PetscInt i : unknowns_) {
            ++start[static_cast<std::size_t>(i) + 1];
        }
        for (std::size_t i = 0; i < num_rows; ++i) {
            start[i + 1] += start[i];
        }
        std::vector<std::size_t> blocks(unknowns_.size());
        std::vector<std::size_t> next(start.begin(), start.end() - 1);
        for (std::size_t b = 0; b + 1 < block_end_.size(); ++b) {
            for (std::size_t k = block_end_[b]; k < block_end_[b + 1]; ++k) {
                blocks[next[static_cast<std::size_t>(unknowns_[k])]++] = b;
            }
        }

        Rows rows;
        rows.begin.reserve(num_rows + 1);
        rows.begin.push_back(0);
        std::vector<std::size_t> last_row(num_rows, num_rows); // last row that took each column
        for (std::size_t i = 0; i < num_rows; ++i) {
            const std::size_t row_start = rows.columns.size();
            last_row[i] = i;
            rows.columns.push_back(static_cast<PetscInt>(i));
            for (std::size_t n = start[i]; n < start[i + 1]; ++n) {
                for (std::size_t k = block_end_[blocks[n]]; k < block_end_[blocks[n] + 1]; ++k) {
                    const PetscInt column = unknowns_[k];
                    if (std::exchange(last_row[static_cast<std::size_t>(column)], i) != i) {
                        rows.columns.push_back(column);
                    }
                }
            }
            std::sort(rows.columns.begin() + static_cast<std::ptrdiff_t>(row_start),
                      rows.columns.end());
            if (!std::in_range<PetscInt>(rows.columns.size())) {
                throw fall_n::Error{
                    fall_n::ErrorKind::usage,
                    "fall_n::petsc::Sparsity: the matrix has more entries than PetscInt "
                    "counts; build PETSc with 64-bit indices"};
            }
            rows.begin.push_back(static_cast<PetscInt>(rows.columns.size()));
        }
        return rows;
    }
};

} // namespace fall_n::petsc
