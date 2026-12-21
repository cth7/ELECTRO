import math
import time
from datetime import datetime
from pathlib import Path

import array_api_compat
import numpy as np
from array_api_compat import array_namespace

from . import geometry, io, physics
from .points import random_sphere


def apply_forces(points, forces, stepsize):
    """Moves each point by its net force multiplied by the step size.

    Args:
        points: Array with shape (num_points, 3). Points are expected to be on
            the unit sphere.
        forces: Array of net forces with shape (num_points, 3).
        stepsize: Float specifying the step size for the current stage.

    Returns:
        out: Array of moved points with shape (num_points, 3).
    """
    # Convert to a Python float to avoid conflict between different types of
    # arrays and to keep the data type of points.
    out = points + float(stepsize) * forces
    return out


def project_to_sphere(points):
    """Projects each point onto the unit sphere.

    Args:
        points: Array with shape (num_points, 3).

    Returns:
        out: Array of points on the unit sphere with shape (num_points, 3).
    """
    xp = array_namespace(points)
    out = points / xp.linalg.vector_norm(points, axis=1, keepdims=True)
    return out


def clip_displacements(old_points, new_points, max_displacement, angles=None):
    """Clips the angle that each point moved, preserving the direction.

    Args:
        old_points: Array with shape (num_points, 3). Points are expected to
            be on the unit sphere.
        new_points: Array with shape (num_points, 3). Points are expected to
            be on the unit sphere.
        max_displacement: Float specifying the maximum angular displacement in
            radians. Use math.inf to disable clipping.
        angles: Array with shape (num_points,) of the angular distances
            between old_points and new_points in radians, as calculated by
            geometry.angular_distances. If None, the angles will be calculated
            in this function. Passing the angles is purely for efficiency when
            they have already been computed externally.

    Returns:
        out: Array of points on the unit sphere with shape (num_points, 3).
    """
    xp = array_namespace(old_points, new_points)
    max_displacement = float(max_displacement)
    # No angle is larger than pi, so no point can need clipping. This also
    # keeps the value finite for math.cos and math.sin below.
    if max_displacement >= math.pi:
        return new_points

    if angles is None:
        angles = geometry.angular_distances(old_points, new_points)
    is_clipped = xp.expand_dims(angles > max_displacement, axis=1)
    # Converting to a Python bool synchronizes GPU devices
    if not bool(xp.any(is_clipped)):
        return new_points

    # Calculate the unit vector at each old point that is tangent to the sphere
    # and points along the great circle toward the new point. Starting from the
    # difference between the points keeps precision for small displacements.
    diff = new_points - old_points
    radial = xp.sum(diff * old_points, axis=1, keepdims=True)
    tangents = diff - radial * old_points
    norms = xp.linalg.vector_norm(tangents, axis=1, keepdims=True)
    # A point that did not move has no tangent vector. Avoid dividing by 0.
    norms = xp.where(is_clipped, norms, xp.ones_like(norms))
    tangents = tangents / norms

    clipped_points = (math.cos(max_displacement) * old_points
                      + math.sin(max_displacement) * tangents)
    # The old points and tangents are orthogonal unit vectors, so
    # cos^2 + sin^2 = 1 keeps the clipped points on the unit sphere, up to
    # rounding errors
    out = xp.where(is_clipped, clipped_points, new_points)
    return out


class Electro:
    """ELECTRO optimizer.

    Performs a multi-stage minimization of the electric potential energy of
    points on the unit sphere. Each stage adds a new, larger sphere size to the
    sum of energies. For example, in the first stage the sphere size of 2 is
    added to the optimization, so the energies between points 1 to 2, 2 to 3,
    3 to 4, etc. are included. In the second stage the sphere size of 3 is
    added. In addition to the energies from the previous stages, the energies
    between points 1 to 3, 2 to 4, 3 to 5, etc. are included. By default the
    sequence of points is circular, so spheres wrap around the ends of the
    sequence. For example, with N points, the spheres of size 3 include points
    N - 1, N and 1, and points N, 1 and 2.

    When antipodal is True, the optimization is done for full spokes. A spoke
    is represented by a point at its head. The calculation of forces will
    include the force between the heads of two spokes, and the head of one
    spoke and the tail of the other.

    Each iteration consists of a gradient update, a projection onto the unit
    sphere and a clipping of angular displacements. When no point moves more
    than the tolerance of the current stage, the optimization advances to the
    next stage. In the last stage, the optimization finishes when no point
    moves more than the tolerance of the last stage.

    When save_dir is given, the optimization is saved to that directory as it
    runs. The contents of the directory are described in electro.io.
    Electro.resume loads the optimization from the latest saved points.
    Resuming produces the same points as an uninterrupted optimization.

    The optimization is initialized with random points generated from a seed.
    The initial points can be replaced through Electro.init_points before the
    first iteration.

    The points start as a NumPy array. To run on another array library or
    device, convert them and assign them to the points attribute, e.g.
    opt.points = torch.asarray(opt.points, device="cuda"). The array namespace,
    device and data type of the new points are used from then on.

    Attributes:
        points: Array with shape (num_points, 3) of the current points.
        iteration: Number of completed iterations.
        stage: Index of the current stage (zero-based).
        stage_iteration: Number of completed iterations in the current stage.
        elapsed_seconds: Total seconds spent in iterations, excluding the time
            spent calculating diagnostics and saving.
        converged: True when the last stage met its tolerance.
        save_dir: Path of the save directory, or None if not saving.
        seed: Seed used to generate the initial points, or None if the initial
            points were given.
        num_points: Number of points on the sphere (excluding antipodes).
        num_stages: Number of stages in the optimization.
        points_dtype: Name of the data type of the points.
    """

    def __init__(self, num_points, sphere_sizes, alphas, stepsizes,
                 max_displacements, tolerances, circular=True,
                 antipodal=False, save_dir=None, points_every=0,
                 points_each_stage=False, seed=None, dtype=np.float64,
                 block_size=1024):
        """Initializes the optimizer.

        The initial points are a NumPy array generated by
        electro.points.random_sphere.

        All arrays of parameters have one value per stage.

        Args:
            num_points: Integer specifying the number of points (excluding
                antipodes).
            sphere_sizes: Array of increasing sphere sizes. Stage k adds the
                sphere size sphere_sizes[k].
            alphas: Array of weightings of the energies of each sphere size.
            stepsizes: Array of step sizes of each stage.
            max_displacements: Array of the maximum angular displacement in
                radians allowed for each stage. Use math.inf to disable
                clipping.
            tolerances: Array of angular displacements in radians. The
                optimization advances past stage k when no point moves more
                than tolerances[k].
            circular: Boolean. If True, the sequence of points is circular
                and spheres can wrap around its ends, as described in
                electro.physics.counts_table. If False, the spheres are those
                used in the paper.
            antipodal: Boolean. If True, the optimization additionally
                includes each point's antipode.
            save_dir: Directory to save the optimization to. It must not
                already contain a saved optimization. Nothing is saved if None.
            points_every: Integer. Saves the points every points_every
                iterations. 0 never saves them periodically. The points are
                also saved when run returns or is interrupted.
            points_each_stage: If True, also saves the points after the last
                iteration of each stage, when the optimization advances to the
                next stage or converges.
            seed: Integer seed of the NumPy random number generator that
                generates the initial points. If None, a random seed is
                chosen. The seed is stored in the seed attribute and saved
                with the parameters.
            dtype: NumPy floating-point data type of the initial points.
            block_size: Integer passed to the force function.
                Computations are done in blocks of this size.
        """
        # Never overwrites a saved optimization
        if save_dir is not None and io.params_path(save_dir).exists():
            raise FileExistsError(
                f"{save_dir} already contains a saved optimization. Use "
                "Electro.resume to continue it.")

        if seed is None:
            seed = np.random.SeedSequence().entropy
        rng = np.random.default_rng(seed)
        initial_points = random_sphere(num_points, rng=rng)

        self.sphere_sizes = np.asarray(sphere_sizes, dtype=np.int64)
        self.alphas = np.asarray(alphas, dtype=np.float64)
        self.stepsizes = np.asarray(stepsizes, dtype=np.float64)
        self.max_displacements = np.asarray(max_displacements,
                                            dtype=np.float64)
        self.tolerances = np.asarray(tolerances, dtype=np.float64)
        self.circular = bool(circular)
        self.antipodal = bool(antipodal)
        self.points_every = int(points_every)
        self.points_each_stage = bool(points_each_stage)
        self.block_size = block_size

        # Attributes
        self.points = np.asarray(initial_points, dtype=dtype)
        self.iteration = 0
        self.stage = 0
        self.stage_iteration = 0
        self.elapsed_seconds = 0.0
        self.converged = False
        self.seed = seed

        # Table of counts for the forces, and the stage it was calculated for
        self._table = None
        self._table_stage = None

        # Saving
        self.save_dir = None if save_dir is None else Path(save_dir)
        self._history_file = None
        if self.save_dir is not None:
            self._save_params()
            io.save_points(self.points, self.save_dir, self.iteration)

    def init_points(self, points):
        """Replaces the initial points with given points.

        Can only be called before the first iteration. Sets the seed attribute
        to None. When save_dir is not None, the parameters and initial points
        are saved again.

        Args:
            points: Array with shape (num_points, 3) of points on the unit
                sphere. Its array namespace, device and data type are used for
                the optimization.
        """
        if self.iteration != 0:
            raise RuntimeError(
                "Initial points can only be set before the first iteration.")
        if points.shape != self.points.shape:
            raise ValueError(
                f"Expected points with shape {tuple(self.points.shape)}, got "
                f"{tuple(points.shape)}.")

        self.points = points
        self.seed = None
        # A table from an interrupted first iteration belongs to the old
        # points' device and data type. Set to None to recalculate the table.
        self._table = None
        self._table_stage = None
        # Overwrite the old parameters and initial points
        if self.save_dir is not None:
            self._save_params()
            io.save_points(self.points, self.save_dir, self.iteration)

    @property
    def num_points(self):
        return int(self.points.shape[0])

    @property
    def num_stages(self):
        return len(self.sphere_sizes)

    @property
    def points_dtype(self):
        # The array API standard does not define how a data type is printed
        # (e.g. PyTorch prints "torch.float64"), so the name is found by
        # comparing with the data types of the array namespace. Names the
        # namespace does not have are skipped rather than compared with None,
        # because NumPy treats None as float64. If nothing matches, the
        # library's own name is used.
        xp = array_namespace(self.points)
        names = [name for name in ("float16", "bfloat16", "float32", "float64")
                 if hasattr(xp, name)
                 and self.points.dtype == getattr(xp, name)]
        return names[0] if names else str(self.points.dtype)

    def step(self):
        """Performs one iteration of the current stage.

        Advances to the next stage, or marks the optimization as converged,
        when no point moved more than the tolerance of the current stage.

        Returns:
            record: Dictionary of the values used and calculated in this
                iteration. This is also the record written to the history file.
                timestamp: Local date and time when the record was created,
                    as an ISO 8601 string with the UTC offset, e.g.
                    "2026-06-23T14:03:27-04:00".
                iteration: Number of completed iterations, including this one.
                stage: Index of the stage of this iteration.
                stage_iteration: Number of completed iterations in the stage,
                    including this one.
                sphere_sizes: List of the sphere sizes included.
                alphas: List of the weightings of the included sphere sizes.
                stepsize: Step size.
                max_displacement: Maximum angular displacement in radians that
                    a point can move, or None if clipping is disabled.
                tolerance: Tolerance in radians for advancing past this stage.
                largest_displacement: Largest angular displacement in radians
                    of any point, after clipping.
                num_clipped: Number of points whose displacements were clipped.
                step_seconds: Seconds spent in this iteration on the core
                    algorithm, excluding calculation of diagnostics and saving.
                elapsed_seconds: Total seconds spent in iterations so far.
        """
        if self.converged:
            raise RuntimeError("The optimization has already converged.")

        start_time = time.perf_counter()
        xp = array_namespace(self.points)
        stage = self.stage

        # Get parameters for the current stage
        sphere_sizes = self.sphere_sizes[:stage + 1]
        alphas = self.alphas[:stage + 1]
        stepsize = float(self.stepsizes[stage])
        max_displacement = float(self.max_displacements[stage])
        tolerance = float(self.tolerances[stage])

        # The table only changes with the stage. Checking the stage it was
        # calculated for also covers resuming.
        if self._table_stage != stage:
            table = physics.counts_table(sphere_sizes, alphas, self.num_points)
            self._table = xp.asarray(
                table,
                dtype=self.points.dtype,
                device=array_api_compat.device(self.points))
            self._table_stage = stage

        old_points = self.points
        forces = physics.net_force(old_points, sphere_sizes, alphas,
                                   circular=self.circular,
                                   antipodal=self.antipodal,
                                   table=self._table,
                                   block_size=self.block_size)
        new_points = apply_forces(old_points, forces, stepsize)
        new_points = project_to_sphere(new_points)
        angles = geometry.angular_distances(old_points, new_points)
        new_points = clip_displacements(old_points, new_points,
                                        max_displacement, angles=angles)
        # Clipped points moved exactly max_displacement, so the largest
        # displacement after clipping is known without recomputing angles.
        # Converting to a Python float also synchronizes GPU devices, so the
        # measured time includes all the queued work.
        largest_displacement = min(float(xp.max(angles)), max_displacement)
        step_seconds = time.perf_counter() - start_time

        num_clipped = int(xp.sum(xp.astype(angles > max_displacement,
                                           xp.int64)))

        record = {
            "timestamp": datetime.now().astimezone().isoformat(
                timespec="seconds"),
            "iteration": self.iteration + 1,
            "stage": stage,
            "stage_iteration": self.stage_iteration + 1,
            "sphere_sizes": sphere_sizes.tolist(),
            "alphas": alphas.tolist(),
            "stepsize": stepsize,
            # JSON cannot store infinity, so no clipping is recorded as None
            "max_displacement": (None if math.isinf(max_displacement)
                                 else max_displacement),
            "tolerance": tolerance,
            "largest_displacement": largest_displacement,
            "num_clipped": num_clipped,
            "step_seconds": step_seconds,
            "elapsed_seconds": self.elapsed_seconds + step_seconds,
        }
        # Saving is done before the state is updated, and the record is
        # written last. If saving is interrupted, the state still matches the
        # last complete record, and points saved without a record are removed
        # on resume.
        if self.save_dir is not None:
            is_points_periodic = (
                self.points_every > 0
                and (self.iteration + 1) % self.points_every == 0)
            # Same check as _update_stage
            is_stage_end = largest_displacement <= tolerance
            if is_points_periodic or (self.points_each_stage and is_stage_end):
                io.save_points(new_points, self.save_dir, self.iteration + 1)
            self._write_record(record)

        self.points = new_points
        self.iteration += 1
        self.stage_iteration += 1
        self.elapsed_seconds += step_seconds
        self._update_stage(largest_displacement, tolerance)

        return record

    def _update_stage(self, largest_displacement, tolerance):
        """Advances to the next stage or converges after an iteration.

        Args:
            largest_displacement: Largest angular displacement of the
                iteration.
            tolerance: Tolerance of the stage of the iteration.
        """
        if largest_displacement <= tolerance:
            if self.stage == self.num_stages - 1:
                self.converged = True
            else:
                self.stage += 1
                self.stage_iteration = 0

    def run(self, max_iterations):
        """Runs iterations until max_iterations or convergence.

        When saving, the points are saved when this returns or is interrupted
        (e.g. with KeyboardInterrupt), and the history file is closed.

        Args:
            max_iterations: Integer specifying the total number of iterations,
                including those completed before the optimization was saved and
                resumed. Calling run again with the same max_iterations
                continues to the same end point.

        Returns:
            self
        """
        try:
            while self.iteration < max_iterations and not self.converged:
                self.step()
        finally:
            if self.save_dir is not None:
                # The points may already have been saved by step, in which
                # case the same file is written again
                io.save_points(self.points, self.save_dir, self.iteration)
                self.close()

        return self

    def close(self):
        """Closes the history file. It is reopened if step is called again."""
        if self._history_file is not None:
            self._history_file.close()
            self._history_file = None

    def _save_params(self):
        """Saves the parameters to the save directory."""
        params = {
            "num_points": self.num_points,
            "points_dtype": self.points_dtype,
            "sphere_sizes": self.sphere_sizes,
            "alphas": self.alphas,
            "stepsizes": self.stepsizes,
            "max_displacements": self.max_displacements,
            "tolerances": self.tolerances,
            "circular": self.circular,
            "antipodal": self.antipodal,
            "points_every": self.points_every,
            "points_each_stage": self.points_each_stage,
            "seed": self.seed,
            "block_size": self.block_size,
        }
        io.save_params(params, self.save_dir)

    def _write_record(self, record):
        """Appends a record to the history file."""
        assert self.save_dir is not None
        if self._history_file is None:
            # Kept open across iterations and closed by close()
            self._history_file = open(  # noqa: SIM115
                io.history_path(self.save_dir), "a", encoding="utf-8",
                newline="\n")
        io.write_record(self._history_file, record)

    @classmethod
    def resume(cls, save_dir):
        """Resumes an optimization from its save directory.

        The optimization continues from the latest saved points that can be
        loaded and have a complete record in the history file. Normally that
        is the newest points file. After a crash, later records or points may
        be incomplete; they are removed, because those iterations will be
        repeated.

        Args:
            save_dir: Save directory of the optimization.

        Returns:
            out: Electro instance that continues saving to save_dir. Its points
                are a NumPy array.
        """
        save_dir = Path(save_dir)
        params = io.load_params(save_dir)
        points, record = io.prepare_resume(save_dir)

        out = cls(params["num_points"], params["sphere_sizes"],
                  params["alphas"], params["stepsizes"],
                  params["max_displacements"], params["tolerances"],
                  circular=params["circular"],
                  antipodal=params["antipodal"],
                  points_every=params["points_every"],
                  points_each_stage=params["points_each_stage"],
                  block_size=params["block_size"])
        out.points = points
        out.seed = params["seed"]

        # Restore the state after the iteration from its record. The record
        # holds the stage of the iteration, so _update_stage applies the same
        # check as step to advance the stage or converge.
        if record is not None:
            out.iteration = record["iteration"]
            out.stage = record["stage"]
            out.stage_iteration = record["stage_iteration"]
            out.elapsed_seconds = record["elapsed_seconds"]
            out._update_stage(record["largest_displacement"],
                              record["tolerance"])

        out.save_dir = save_dir
        return out
