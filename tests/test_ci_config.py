import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

CI = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


def _test_job_steps() -> list[dict]:
    config = yaml.safe_load(CI.read_text())
    return config["jobs"]["test"]["steps"]


def _step_named(name: str) -> dict:
    steps = [step for step in _test_job_steps() if step.get("name") == name]
    assert len(steps) == 1, f"expected exactly one step named {name!r}, found {len(steps)}"
    return steps[0]


def test_ci_runs_the_whole_suite_measuring_the_package_and_the_scripts():
    # Bug caught: a --cov=<pkg> flag replaces coverage's configured `source`, so dropping
    # --cov=scripts from the CI step silently stops measuring the scripts that carry the
    # 0 / 1 / 2 exit-code contract, while the job stays green. Also catches the coverage gate
    # being dropped, or a `-m` filter creeping back in and taking the Metal tests out of the
    # required step (the runner reports a Metal device and the kernel suite passed there).
    step = _step_named("Test (required)")
    args = shlex.split(step["run"])
    assert "--cov=mlx_dfloat" in args
    assert "--cov=scripts" in args
    assert "--cov-fail-under=85" in args
    assert "-m" not in args
    assert "continue-on-error" not in step


def test_ci_runs_the_gpu_decoder_selftest_as_a_required_step():
    # Bug caught: the self-check dropped from CI, or marked continue-on-error, so a runner whose GPU
    # decodes wrong bits would still go green.
    step = _step_named("GPU decoder self-check")
    assert step["run"].strip() == "uv run mlx-dfloat selftest"
    assert "continue-on-error" not in step
    assert "if" not in step


def test_ci_checks_that_the_built_wheel_ships_the_canary_data_as_a_required_step():
    # Bug caught: a packaging change (an exclude, a moved directory, a data file outside the package) that drops
    # the canary files from the wheel: every install would then refuse its GPU decoder or fail on first
    # decode, while the checkout-based tests all pass. Also catches the step marked continue-on-error or
    # made conditional, and a listing check that forgets one of the three files.
    steps = _test_job_steps()
    step = _step_named("Wheel ships the canary data")
    assert "continue-on-error" not in step
    assert "if" not in step
    run = step["run"]
    assert "uv build --wheel --out-dir dist" in run
    assert "zipfile" in run or "unzip" in run
    for name in ("qwen3_4b_layer0_4blocks.npz", "qwen3_4b_layer0_4blocks.json", "long_codes.npz"):
        assert name in run
    names = [s.get("name") for s in steps]
    assert names.index("Wheel ships the canary data") > names.index("GPU decoder self-check")


def test_the_metal_probe_stays_informational_and_no_separate_metal_suite_exists():
    # Bug caught: the device probe turned into a red required gate (continue-on-error dropped), or
    # the Metal tests split back out into an informational step that can go red unnoticed.
    probe = _step_named("Metal capability probe (informational)")
    assert probe["continue-on-error"] is True
    names = [step.get("name", "") for step in _test_job_steps()]
    assert not any("Metal suite" in name for name in names)


def _integration_job() -> dict:
    return yaml.safe_load(CI.read_text())["jobs"]["integration"]


SYNC = "uv sync --locked --group dev --extra mflux"
_ROW_CONDITION = re.compile(r"matrix\.mflux == '([^']+)'")


def _runs_on_row(row: str) -> list[str]:
    """The commands the lane runs on one matrix row: step conditions applied, ``matrix.mflux`` filled in."""
    runs = []
    for step in _integration_job()["steps"]:
        if "if" in step:
            condition = _ROW_CONDITION.fullmatch(str(step["if"]))
            assert condition, f"a condition this test cannot read: {step['if']!r}"
            if condition.group(1) != row:
                continue
        if "run" in step:
            runs.append(step["run"].replace("${{ matrix.mflux }}", row))
    return runs


def test_the_mflux_lane_installs_the_locked_extra_and_proves_it_ran_tests():
    # Bug caught: the lane not starting from the lock (torch and transformers float to
    # whatever resolves that day), a sanity step reading `mflux.__version__` (mflux has none, so the
    # job dies before a single test), dropping `-m mflux` / `--run-network`, or a lane that goes
    # green having collected zero mflux tests. The literal rows are the check names on main:
    # `integration (0.24.0)` is a required one, so renaming it blocks every merge.
    job = _integration_job()
    assert job["strategy"]["matrix"]["mflux"] == ["0.24.0", "0.25.0"]
    runs = [step.get("run", "") for step in job["steps"]]
    assert SYNC in runs
    assert not any("__version__" in run for run in runs)
    assert any("importlib.metadata" in run and "version('mflux')" in run for run in runs)
    uv_runs = [run for run in runs if "uv run" in run]
    # sanity + lane + six per-model and ten per-module coverage gates + the collection check
    assert len(uv_runs) == 19
    pytest_runs = [shlex.split(run) for run in runs if run.startswith("uv run --no-sync pytest")]
    tests = [args for args in pytest_runs if "--co" not in args]
    assert len(tests) == 1
    assert {"-m", "mflux", "--run-network", "-rs"} <= set(tests[0])
    # model.py has no offline test at all (every test is @pytest.mark.mflux), so only this lane
    # measures it (the required job's gate omits it; see pyproject.toml). The same holds for the
    # init.py modules, which drive mflux's loaders; each is gated on its own after this step.
    assert "--cov=mlx_dfloat.mflux.flux1.model" in tests[0]
    assert "--cov=mlx_dfloat.mflux.flux1.init" in tests[0]
    assert "--cov-config=.coveragerc-integration" in tests[0]
    # No combined threshold: one module's lines would dilute another's; the per-file steps after
    # this one are the lane's gates.
    assert not any(arg.startswith("--cov-fail-under") for arg in tests[0])
    guard = [run for run in runs if "--co" in run and "grep -c" in run]
    assert len(guard) == 1
    assert "-m mflux" in guard[0]
    assert "-ge 2" in guard[0]


def test_the_mflux_lane_fails_when_the_installed_mflux_is_not_the_one_its_row_names():
    # Bug caught: the lane named for one mflux release (the matrix row, which is the required check's name on main)
    # while the environment holds another (a stale lock on the newest row, a skipped install on the oldest), and the
    # lane stays green. The sanity step must compare the installed version with the row and exit non-zero, on every row.
    steps = _integration_job()["steps"]
    sanity = [step for step in steps if "version('mflux')" in step.get("run", "")]
    assert len(sanity) == 1
    assert "== '${{ matrix.mflux }}'" in sanity[0]["run"]
    assert "sys.exit(" in sanity[0]["run"]
    assert "if" not in sanity[0]
    assert "continue-on-error" not in sanity[0]


def _run_sanity_step(root: Path, *, row: str, installed: str) -> subprocess.CompletedProcess[str]:
    """Run the sanity step's command as the runner does (``bash -e``), in an environment holding ``installed``."""
    [command] = [
        run
        for step in _integration_job()["steps"]
        if "version('mflux')" in (run := step.get("run", ""))
    ]
    command = command.replace("${{ matrix.mflux }}", row)
    assert "${{" not in command
    packages, bin_dir = root / "packages", root / "bin"
    for module in ("mflux/__init__.py", "mlx/__init__.py", "mlx/core.py"):
        (packages / module).parent.mkdir(parents=True, exist_ok=True)
        (packages / module).touch()
    dist_info = packages / f"mflux-{installed}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: mflux\nVersion: {installed}\n"
    )
    # A stand-in for `uv run --no-sync python ...` that runs this interpreter; any other uv command is an error.
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/bin/sh\n[ "$1 $2 $3" = "run --no-sync python" ] || exit 97\nshift 3\nexec "$TEST_PYTHON" "$@"\n'
    )
    uv.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(packages),
        "TEST_PYTHON": sys.executable,
    }
    return subprocess.run(
        ["bash", "-e", "-c", command],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(("row", "other"), [("0.24.0", "0.25.0"), ("0.25.0", "0.24.0")])
def test_the_sanity_command_passes_on_the_rows_mflux_and_fails_on_another(row, other, tmp_path):
    # Bug caught: a sanity command that cannot fail (`|| true` appended, its output piped into another command, the
    # exit codes swapped or both 0), so a row tests another mflux release than the one its check is named for.
    for name in ("right", "wrong"):
        (tmp_path / name).mkdir()
    right = _run_sanity_step(tmp_path / "right", row=row, installed=row)
    assert right.returncode == 0, right.stderr
    assert right.stdout == f"mflux {row}\n"
    wrong = _run_sanity_step(tmp_path / "wrong", row=row, installed=other)
    assert wrong.returncode != 0
    assert f"mflux {other} is installed, the row is named for {row}" in wrong.stderr


def test_every_step_of_the_mflux_lane_runs_on_both_rows_except_the_oldest_rows_install():
    # Bug caught: an `if` on the tests, a coverage gate or any other step (or on the job), or a command that reads the
    # row and does less on one of them: that row's check stays green having skipped the work.
    job = _integration_job()
    assert "if" not in job
    install = {
        "name": "Install the oldest supported mflux over the lock",
        "if": "matrix.mflux == '0.24.0'",
        "run": 'uv pip install "mflux==${{ matrix.mflux }}"',
    }
    assert [step for step in job["steps"] if "if" in step] == [install]
    reads_the_row = [step for step in job["steps"] if "matrix." in yaml.safe_dump(step)]
    assert len(reads_the_row) == 2  # the install and the sanity step
    assert reads_the_row[0] == install
    assert "version('mflux')" in reads_the_row[1]["run"]


def test_a_red_step_of_the_mflux_lane_fails_its_row():
    # Bug caught: continue-on-error on the job or on one of its steps (the tests, a coverage gate), so the row's check
    # is green over a failure.
    job = _integration_job()
    assert "continue-on-error" not in job
    assert [step for step in job["steps"] if "continue-on-error" in step] == []


def test_the_mflux_lanes_matrix_lists_its_rows_and_nothing_else():
    # Bug caught: `exclude` dropping a listed row (its check never reports), or `include` or a second axis adding rows
    # under other names.
    assert set(_integration_job()["strategy"]["matrix"]) == {"mflux"}


def test_the_oldest_row_installs_its_own_mflux_over_the_locked_sync():
    # Bug caught: the 0.24.0 row left on the lock's mflux (no install, or a condition naming another release), an
    # install before the sync that the sync undoes, or after the first step that reads the environment, or an install
    # that names more than mflux or lets it float (torch, transformers and mlx must stay the locked ones).
    from mlx_dfloat.mflux._versions import MIN_MFLUX

    runs = _runs_on_row(MIN_MFLUX)
    installs = [run for run in runs if "uv pip" in run]
    assert [shlex.split(run) for run in installs] == [["uv", "pip", "install", "mflux==0.24.0"]]
    first_use = next(i for i, run in enumerate(runs) if "uv run" in run)
    assert runs.index(SYNC) < runs.index(installs[0]) < first_use


def test_the_newest_row_runs_what_the_lock_installs():
    # Bug caught: the install step running on every row, so the 0.25.0 row installs its own release over a lock that
    # pins another one, and the sanity step can no longer see the stale lock.
    from mlx_dfloat.mflux._versions import NEWEST_TESTED_MFLUX

    runs = _runs_on_row(NEWEST_TESTED_MFLUX)
    assert SYNC in runs
    assert not any("uv pip" in run for run in runs)


def test_nothing_in_the_mflux_lane_syncs_again_after_the_first_sync():
    # Bug caught: a plain `uv run` or a second `uv sync`, which puts the lock's mflux back, so the 0.24.0 row tests
    # 0.25.0 under the old release's name from that step on.
    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    assert [run for run in runs if "uv sync" in run] == [SYNC]
    later = runs[runs.index(SYNC) + 1 :]
    assert sum("uv run" in run for run in runs) == sum("uv run" in run for run in later)
    for run in later:
        assert run.count("uv run") == run.count("uv run --no-sync "), run


def test_one_mflux_row_failing_does_not_cancel_the_other():
    # Bug caught: fail-fast left at its default (true), so a red row cancels the other and hides whether the break is
    # one release's or both.
    assert _integration_job()["strategy"]["fail-fast"] is False


def test_the_mflux_lane_gates_the_model_module_on_its_own():
    # Bug caught: model.py's lines diluted by init.py's in the lane's combined 80 % gate, so the
    # module with no offline test at all could drop far below 80 % while the job stays green; or
    # the per-file report running before the lane's pytest has written the data.
    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    report = "uv run --no-sync coverage report --include='*/mflux/flux1/model.py' --fail-under=80"
    assert report in runs
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    assert runs.index(report) == lane + 1


def test_the_mflux_lane_measures_and_gates_the_zimage_model_module_on_its_own():
    # Bug caught: zimage/model.py (every test @pytest.mark.mflux) omitted from the required job's gate but measured
    # by no job either, so its coverage could fall to zero with every check green; or its gate diluted by
    # flux1/model.py's lines, or run before the lane's pytest wrote the data.
    import tomllib

    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    assert "--cov=mlx_dfloat.mflux.zimage.model" in shlex.split(runs[lane])
    report = "uv run --no-sync coverage report --include='*/mflux/zimage/model.py' --fail-under=80"
    assert report in runs
    assert lane < runs.index(report) < lane + 3
    pyproject = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())
    assert "src/mlx_dfloat/mflux/zimage/model.py" in pyproject["tool"]["coverage"]["run"]["omit"]


def test_the_mflux_lane_measures_and_gates_the_flux2_model_module_on_its_own():
    # Bug caught: flux2/model.py (every test @pytest.mark.mflux) omitted from the required job's gate but measured
    # by no job either, so its coverage could fall to zero with every check green; or its gate diluted by the other
    # model modules' lines, or run before the lane's pytest wrote the data.
    import tomllib

    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    assert "--cov=mlx_dfloat.mflux.flux2.model" in shlex.split(runs[lane])
    report = "uv run --no-sync coverage report --include='*/mflux/flux2/model.py' --fail-under=80"
    assert report in runs
    assert lane < runs.index(report) < lane + 4
    pyproject = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())
    assert "src/mlx_dfloat/mflux/flux2/model.py" in pyproject["tool"]["coverage"]["run"]["omit"]


def test_the_mflux_lane_measures_and_gates_the_qwen21_model_module_on_its_own():
    # Bug caught: qwen21/model.py (every test @pytest.mark.mflux) omitted from the required job's gate but measured
    # by no job either, so its coverage could fall to zero with every check green; or its gate diluted by the other
    # model modules' lines, or run before the lane's pytest wrote the data; or Qwen's init.py and transformer.py not
    # reported in the lane beside its model (the lane's mflux-only tests cover lines the main job's report cannot).
    import tomllib

    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    args = shlex.split(runs[lane])
    assert "--cov=mlx_dfloat.mflux.qwen21.model" in args
    assert "--cov=mlx_dfloat.mflux.qwen21.init" in args
    assert "--cov=mlx_dfloat.mflux.qwen21.transformer" in args
    report = "uv run --no-sync coverage report --include='*/mflux/qwen21/model.py' --fail-under=80"
    assert report in runs
    assert lane < runs.index(report) < lane + 5
    pyproject = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())
    assert "src/mlx_dfloat/mflux/qwen21/model.py" in pyproject["tool"]["coverage"]["run"]["omit"]


def test_the_mflux_lane_measures_and_gates_the_ernie_model_module_on_its_own():
    # Bug caught: ernie/model.py (every test @pytest.mark.mflux) omitted from the required job's gate but measured by
    # no job either, so its coverage could fall to zero with every check green; or its gate diluted by the other model
    # modules' lines, or run before the lane's pytest wrote the data; or ERNIE's init.py and transformer.py not
    # measured in the lane beside its model (each is gated on its own, see the test below).
    import tomllib

    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    args = shlex.split(runs[lane])
    assert "--cov=mlx_dfloat.mflux.ernie.model" in args
    assert "--cov=mlx_dfloat.mflux.ernie.init" in args
    assert "--cov=mlx_dfloat.mflux.ernie.transformer" in args
    report = "uv run --no-sync coverage report --include='*/mflux/ernie/model.py' --fail-under=80"
    assert report in runs
    assert lane < runs.index(report) < lane + 6
    pyproject = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())
    assert "src/mlx_dfloat/mflux/ernie/model.py" in pyproject["tool"]["coverage"]["run"]["omit"]


def test_the_mflux_lane_measures_and_gates_the_krea2_model_module_on_its_own():
    # Bug caught: krea2/model.py (every test @pytest.mark.mflux) omitted from the required job's gate but measured by
    # no job either, so its coverage could fall to zero with every check green; or its gate diluted by the other model
    # modules' lines, or run before the lane's pytest wrote the data; or Krea 2's init.py and transformer.py not
    # measured in the lane beside its model (each is gated on its own, see the test below).
    import tomllib

    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    args = shlex.split(runs[lane])
    assert "--cov=mlx_dfloat.mflux.krea2.model" in args
    assert "--cov=mlx_dfloat.mflux.krea2.init" in args
    assert "--cov=mlx_dfloat.mflux.krea2.transformer" in args
    report = "uv run --no-sync coverage report --include='*/mflux/krea2/model.py' --fail-under=80"
    assert report in runs
    assert lane < runs.index(report) < lane + 7  # the sixth per-model gate after the lane
    pyproject = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())
    assert "src/mlx_dfloat/mflux/krea2/model.py" in pyproject["tool"]["coverage"]["run"]["omit"]


def _config() -> dict:
    return yaml.safe_load(CI.read_text())


def _live_test_step(job: dict) -> dict:
    live = [
        step
        for step in job["steps"]
        if str(step.get("run", "")).startswith("uv run --no-sync pytest")
        and "--co" not in shlex.split(step["run"])
    ]
    assert len(live) == 1
    return live[0]


def test_only_the_live_test_step_of_the_mflux_lane_gets_the_hub_token():
    # Bug caught: the HF_TOKEN env dropped from the lane's pytest step, or renamed to something
    # huggingface_hub does not read, or blanked by an override: the three live tokenizer tests then skip
    # on every CI run (`get_token() is None` on the runner) and the lane stays green while the gated
    # base-repo path is never exercised there. Also caught: the network marker gated off again, which
    # makes the token useless; and the token widened to the job, the workflow, another step or the
    # default lane, where the checkout and setup-uv actions and the collection and coverage steps
    # would read it for no reason. Only the value's presence can be checked here: an unset secret
    # expands to "" and the tests skip, so this test proves the wiring, not that the secret exists.
    config = _config()
    job = config["jobs"]["integration"]
    live = _live_test_step(job)
    assert live.get("env", {}).get("HF_TOKEN") == "${{ secrets.HF_TOKEN }}"
    assert "--run-network" in shlex.split(live["run"])
    others = [step for step in job["steps"] if step is not live]
    assert not any("HF_TOKEN" in (step.get("env") or {}) for step in others)
    assert "HF_TOKEN" not in (job.get("env") or {})
    assert "HF_TOKEN" not in (config.get("env") or {})
    assert "HF_TOKEN" not in yaml.safe_dump(config["jobs"]["test"])
    assert "HF_TOKEN" not in yaml.safe_dump(config["jobs"]["build"])


def test_the_workflow_token_is_read_only():
    # Bug caught: the `permissions` block dropped, so the workflow's GITHUB_TOKEN falls back to the
    # repository default (read/write on older defaults), in a workflow whose mflux lane now carries a
    # Hub secret; or a write scope added without a step that needs it.
    assert _config()["permissions"] == {"contents": "read"}


# The family modules that drive mflux (its loaders, its transformer classes): their mflux-free tests leave them at
# 40-60 % in the required job, so that job's gate omits them and the mflux lane gates each one at 80 %, as it does
# model.py. flux1/transformer.py and zimage/transformer.py stay in the required gate: their offline tests (the seam
# fakes) cover them past 90 % without mflux, while the lane alone reaches only 57 % of flux1/transformer.py.
MFLUX_ONLY = [
    "flux1/init",
    "zimage/init",
    "flux2/init",
    "flux2/transformer",
    "qwen21/init",
    "qwen21/transformer",
    "ernie/init",
    "ernie/transformer",
    "krea2/init",
    "krea2/transformer",
]


def test_the_mflux_only_modules_are_omitted_from_the_required_gate_and_gated_in_the_lane():
    # Bug caught: a module omitted from the required job's 85 % gate but measured or gated by no job (its coverage
    # could fall to zero with every check green), a gate diluted by another module's lines, a gate run before the
    # lane's pytest wrote the data, or a module that runs without mflux (names.py, memory.py, the two seam-covered
    # transformer.py files) dropped from the required gate.
    import tomllib

    omit = tomllib.loads((CI.parents[2] / "pyproject.toml").read_text())["tool"]["coverage"]["run"][
        "omit"
    ]
    runs = [step.get("run", "") for step in _integration_job()["steps"]]
    lane = next(
        i
        for i, run in enumerate(runs)
        if run.startswith("uv run --no-sync pytest") and "--co" not in shlex.split(run)
    )
    args = shlex.split(runs[lane])
    collect = next(i for i, run in enumerate(runs) if "--co" in run and "grep -c" in run)
    for module in MFLUX_ONLY:
        family, name = module.split("/")
        assert f"src/mlx_dfloat/mflux/{module}.py" in omit, module
        assert f"--cov=mlx_dfloat.mflux.{family}.{name}" in args, module
        report = f"uv run --no-sync coverage report --include='*/mflux/{module}.py' --fail-under=80"
        assert report in runs, module
        assert lane < runs.index(report) < collect, module
    for kept in (
        "flux1/transformer",
        "zimage/transformer",
        "krea2/names",
        "krea2/memory",
        "ernie/memory",
    ):
        assert f"src/mlx_dfloat/mflux/{kept}.py" not in omit, kept


def test_the_ci_lane_rows_are_the_oldest_supported_and_the_newest_tested_release():
    # Bug caught: NEWEST_TESTED_MFLUX bumped without the lane's row, or the reverse, so the untested-mflux warning
    # names a release CI never ran; or the floor's row dropped, so mflux>=0.24 is promised and nothing tests 0.24.
    from mlx_dfloat.mflux._versions import MIN_MFLUX, NEWEST_TESTED_MFLUX

    assert _integration_job()["strategy"]["matrix"]["mflux"] == [MIN_MFLUX, NEWEST_TESTED_MFLUX]


LATEST = CI.parent / "mflux-latest.yml"


def _latest() -> dict:
    return yaml.safe_load(LATEST.read_text())


def _latest_triggers() -> dict:
    config = _latest()
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    return config.get("on", config.get(True))


def _latest_steps() -> list[dict]:
    return _latest()["jobs"]["test-mflux-latest"]["steps"]


def _latest_runs() -> list[str]:
    return [str(step.get("run", "")) for step in _latest_steps()]


def _latest_pytest_steps() -> list[dict]:
    return [step for step in _latest_steps() if "pytest" in str(step.get("run", ""))]


def test_the_scheduled_job_runs_only_on_its_schedule_or_by_hand():
    # Bug caught: a pull_request, pull_request_target or push trigger added, so code from a fork runs in this job, or
    # the job becomes a check on every pull request (a new mflux release would then block unrelated merges).
    triggers = _latest_triggers()
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert len(triggers["schedule"]) == 1
    assert set(triggers["schedule"][0]) == {"cron"}


def test_the_scheduled_job_token_is_read_only_and_has_no_environment():
    # Bug caught: a write scope on the job's token, a job-level permissions block widening the workflow's, or an
    # environment (which would hand the job that environment's secrets).
    config = _latest()
    assert config["permissions"] == {"contents": "read"}
    for job in config["jobs"].values():
        assert "permissions" not in job
        assert "environment" not in job


def test_the_scheduled_job_reads_no_secret_and_no_hub_token():
    # Bug caught: a `${{ secrets.* }}` expression or an HF_TOKEN anywhere in the workflow (env, step, comment turned
    # into code), giving a job that installs an unreviewed mflux release a credential to leak.
    text = LATEST.read_text()
    assert "secrets." not in text
    assert "HF_TOKEN" not in text


def test_the_scheduled_job_tests_offline():
    # Bug caught: a test step without HF_HUB_OFFLINE (a test could then dial the Hub), the value written so YAML
    # reads it as a number, or `--run-network` turning the live tests on.
    pytest_steps = _latest_pytest_steps()
    assert len(pytest_steps) == 2
    for step in pytest_steps:
        assert step.get("env", {}).get("HF_HUB_OFFLINE") == "1"
    assert "--run-network" not in LATEST.read_text()


def test_the_scheduled_job_keeps_no_cache_and_no_credentials():
    # Bug caught: a cache shared between runs carrying one run's environment into the next (or another workflow's
    # into this one), or the checkout leaving the repository token in .git/config for every later step to read.
    steps = _latest_steps()
    assert not any(str(step.get("uses", "")).startswith("actions/cache") for step in steps)
    setup_uv = [
        step for step in steps if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]
    assert len(setup_uv) == 1
    assert setup_uv[0]["with"]["enable-cache"] is False
    checkout = [step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkout) == 1
    assert checkout[0]["with"]["persist-credentials"] is False


def test_every_uv_run_in_the_scheduled_job_skips_the_sync():
    # Bug caught: a plain `uv run`, which re-syncs to the lock and silently puts the locked mflux back, so the job
    # tests the old release under the new one's name.
    uv_runs = [run for run in _latest_runs() if "uv run" in run]
    assert len(uv_runs) == 3  # the version print and the two pytest steps
    for run in uv_runs:
        assert run.count("uv run") == run.count("uv run --no-sync "), run


def test_the_scheduled_job_has_a_timeout_and_cannot_pass_on_a_failure():
    # Bug caught: no timeout (a hung run holds a macOS runner for six hours), or continue-on-error letting a red
    # step finish green.
    job = _latest()["jobs"]["test-mflux-latest"]
    assert isinstance(job.get("timeout-minutes"), int)
    assert job["timeout-minutes"] > 0
    assert "continue-on-error" not in yaml.safe_dump(job)


def test_the_scheduled_job_upgrades_only_mflux_and_prints_the_versions():
    # Bug caught: the job testing the locked mflux (no upgrade, or an upgrade before the sync that the sync undoes),
    # a bare --upgrade that moves mlx, torch and the rest too (a red run could then not be read as mflux's), no
    # record of which mflux, mlx and Pillow ran, or the mflux tests dropped from the job.
    runs = _latest_runs()
    sync = runs.index("uv sync --locked --group dev --extra mflux")
    upgrade = [i for i, run in enumerate(runs) if run.startswith("uv pip install")]
    assert len(upgrade) == 1
    args = shlex.split(runs[upgrade[0]])
    assert args[:3] == ["uv", "pip", "install"]
    assert args[3:] == ["--upgrade-package", "mflux", "mflux>=0.24"]
    assert sync < upgrade[0]
    prints = [i for i, run in enumerate(runs) if "importlib.metadata" in run]
    assert len(prints) == 1
    assert all(f'"{name}"' in runs[prints[0]] for name in ("mflux", "mlx", "pillow"))
    assert upgrade[0] < prints[0]
    pytest_runs = [shlex.split(str(step["run"])) for step in _latest_pytest_steps()]
    marked, default = pytest_runs
    assert marked[marked.index("-m") + 1] == "mflux"
    assert "-m" not in default
    assert prints[0] < runs.index(str(_latest_pytest_steps()[0]["run"]))


def test_the_scheduled_jobs_whole_suite_runs_after_a_red_mflux_step():
    # Bug caught: the whole-suite step skipped once the mflux step (the fingerprint among it) is red, so a run that
    # flags a changed module hides whether anything else broke. `!cancelled()` still stops on a manual cancel.
    marked, whole = _latest_pytest_steps()
    assert "-m" in shlex.split(str(marked["run"]))
    assert whole.get("if") == "${{ !cancelled() }}"
