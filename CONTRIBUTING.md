# Contributing to DVM

**English** | [简体中文](CONTRIBUTING.zh.md)

DVM welcomes bug reports, documentation, tests, new operators, compiler and runtime improvements, and framework
integrations. You can contribute through a fork without write access to the upstream repository. Use issues and pull
requests to keep design discussions, review decisions, and validation results available to the community.

## Choose a contribution

- **Report a problem:** Search [existing issues](https://github.com/mindspore-ai/dvm/issues), then use the
  [bug-report template](https://github.com/mindspore-ai/dvm/issues/new/choose). Include the DVM commit, environment,
  minimal reproduction, expected and actual behavior, and relevant logs.
- **Improve documentation or tests:** Submit a focused PR. Update examples when the interfaces they use change.
- **Propose a feature or integration:** Open a Feature Issue or RFC before substantial implementation. Describe the
  use case, proposed interfaces, supported devices and data types, compatibility impact, and acceptance criteria.
  Ask the relevant [maintainers](CODEOWNERS) to review the design.
- **Optimize compilation or execution:** Describe the workload and bottleneck. Compare correctness, compilation
  overhead, execution time, and memory use as applicable under the same hardware, shapes, data types, and configuration.

If you are unsure where a change belongs, describe it in an issue and refer to [CODEOWNERS](CODEOWNERS).
Keep discussion respectful, respond to technical feedback, and record decisions in the issue or PR.

## Important Notes
As a just-in-time (JIT) compiler, the performance of the code generator (CodeGen) is the most critical metric for DVM.
To ensure efficient real-time CodeGen capabilities, please adhere to the following principles:

- Prioritize simplicity: Write concise, straightforward code. Avoid unnecessary complexity or "showing off" technical
  tricks; ievery line of code should be well-justified. Do not over-engineer for extensibility.
- Avoid dynamic heap allocation: Except for performance-insensitive tasks—such as `das`, `dump`, or `inspect`. refrain
  from triggering dynamic heap allocations within function scopes. This includes avoiding the use of standard library
 containers (e.g., `std::vector`) as local variables if they involve heap allocation.
- Separate core functionality from debugging/diagnostics:
 1. DVM does not perform additional validation for invalid graph inputs; such validation must be handled by the upstream
    integration layers (e.g., graph fusion frameworks or custom operator integration layers).
 2. For invalid CodeGen inputs (such as invalid shape information), avoid performing dynamic checks during the CodeGen
    process itself. Instead, use the `inspect` mechanism to proactively identify and locate such issues.
- Keep CI test cases concise and efficient: Given that the combinatorial space of shapes, data types, and computation types
  is astronomically large, do not attempt to include every possible combination in your test cases. Instead, use a
  cross-coverage approach aligned with the functional implementation logic.
- The use of AI agent tools is permitted, provided that you fully understand every line of code generated and ensure it
  complies with the principles above. In practice, code or test cases generated directly by AI usually require significant
  refinement and optimization to meet these requirements.

## Prepare your development environment

Fork [DVM on GitHub](https://github.com/mindspore-ai/dvm), replace `YOUR_GITHUB_USERNAME` below, and create a branch
from the intended upstream target. Use `master` for normal development; agree on the target branch with maintainers
for release fixes.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/dvm.git
cd dvm
git remote add upstream https://github.com/mindspore-ai/dvm.git
git fetch upstream
git switch -c feat/your-change upstream/master
```

Run the following commands from the repository root in an activated Python environment. Install dependencies before
sourcing the DVM environment script so that it can locate pybind11:

```bash
python -m pip install -r requirements.txt 'setuptools>=64' wheel 'pybind11>=2.10'
```

To build just the libraries or a single Python package, pass one of the following options to `build.sh`. [Build script](build.sh)

| Option | Main output files | Output directory |
| --- | --- | --- |
| `-l` | DVM static library `libdvm.a`, shared library `libdvm.so`, and Python extension `_dvm_py.so`. Ascend builds also produce device kernel binaries for c220 and c310. | `output/` |
| `-r` | Python wheel for `dvm_py` | `dist/` |
| `-t` | Python wheel for `torch_dvm` (CUDA only) | `dist/` |

Both backend development examples below use `-l`. During the build, `make` copies `_dvm_py.so` into `python/dvm/`
so examples and tests can import `dvm` directly from this checkout. [Makefile](Makefile)

### Ascend NPU

Follow the [environment requirements](README.md#环境配置): Linux, Ascend NPU hardware, CANN 8.5 or later, and a
C++17 compiler. The README lists the tested compiler versions and supported Ascend hardware. Replace the CANN path
below with your installation path:

```bash
source /path/to/ascend-toolkit/set_env.sh
source env.sh
bash build.sh -b npu -l -j8
python -c "import dvm; print(dvm.__file__)"
DEVICE_ID=0 python examples/01_add.py
```

To also build the `dvm_py` wheel, omit `-l` from the Ascend command above. To build only the wheel, use `-r`,
which compiles the extension in a separate directory. The wheel is written to `dist/` and includes `libdvm.so`,
`_dvm_py.so`, and the public header `dvm.h`. [Wheel build](packages/dvm_py/setup.py)

[env.sh](env.sh) adds this checkout to `PYTHONPATH`. The printed import path should point to `python/dvm/__init__.py`
in this checkout. Rebuild after changing DVM's C++ sources or device kernel code. Select an available device with
`DEVICE_ID` when running examples or tests. To compile host code with Clang, run `CXX=clang++ make -j8`.

See the [development notes](docs/development.md) for simulator debugging, the [user guide](docs/tutorial.md) for the
Python API, the [C++ example](examples/cc/README.md) for linking `libdvm.a`, and the
[TorchNPU guide](docs/pytorch.md) for framework integration.

### CUDA backend development

Building DVM's CUDA backend requires the CUDA Toolkit and a compatible host C++ compiler. The tests below require an NVIDIA GPU
and a compatible driver. Set `CUDA_HOME` before sourcing `env_gpu.sh` to select a specific toolkit.
The script sets `DVM_ARCH=gpu`. For a non-system
installation, add the directory containing `libcudart.so` to `LD_LIBRARY_PATH` so Python can load the extension.
The example covers the `lib64` and `lib` layouts and uses `sm_70` for a V100 with CUDA 12.6.
Choose an architecture supported by both your GPU and toolkit. [CUDA environment script](env_gpu.sh)

```bash
source env_gpu.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_ARCH=sm_70 bash build.sh -l -j8
python -c "import dvm; print(dvm.__file__)"
DEVICE_ID=0 python -m pytest -v tests/ut/test_elemwise.py -m platform_gpu
```

To build the default multi-architecture `cu132` wheel for `torch_dvm`, use CUDA Toolkit 13.2
(`nvcc` 13.2) and a Python environment with CUDA-enabled PyTorch where `torch.version.cuda == "13.2"`.
Run `bash build.sh -t` in that environment. For other CUDA targets, see the [wheel installation guide](torch/README.md#installation).

The two backends share build output names. Clean and rebuild when switching backends. When returning to Ascend,
use a fresh shell or unset `DVM_ARCH` before sourcing `env.sh`.

With the CUDA build of DVM and a matching `torch_dvm` wheel installed, run
`python -m pytest -m platform_gpu` from the repository root to select GPU tests in both `tests/ut` and `torch/tests`.
Use `-m "platform_gpu and onecard"` for single-GPU tests or `-m "platform_gpu and allcards"` for multi-GPU tests.
Report the tested configuration and unsupported cases explicitly.

## Follow the code and documentation conventions

- Follow the surrounding code and the repository's [.clang-format](.clang-format) for C++ formatting. Preserve license
  headers and add appropriate headers to new source files.
- Keep changes focused. Add regression coverage for bug fixes and tests for new operators, data types, shapes,
  compiler passes, and runtime behavior.
- Keep the [C++ interfaces](include/dvm.h), [Python bindings](src/pybind_api.cc),
  [Python type declarations](python/dvm/_dvm_py.pyi), documentation, and examples consistent when changing public APIs.
- Document device restrictions, numerical tolerances, compatibility changes, and new dependencies.
- When a document has English and Chinese versions, update both in the same change. Edit single-language documents
  in their existing language.
- Check Markdown formatting, relative links, anchors, and example commands. Run `git diff --check` before submission.

## Validate your change

Run tests appropriate to the affected behavior after building DVM. Many tests in `tests/ut/` execute device kernels;
the directory name does not imply that they can run on a CPU-only machine. Check each test's device requirements and
the markers in [pytest.ini](pytest.ini).

| Change | Expected validation |
| --- | --- |
| Documentation only | Markdown formatting, links, anchors, and changed commands or examples; explain why device tests are not applicable. |
| Operators, tiling, passes, or code generation | Affected tests in `tests/ut/`, including a regression case for a bug fix; cover relevant shapes, data types, and device architectures. |
| Runtime or integration behavior | Relevant tests in `tests/st/` and affected Python or C++ examples on the target hardware. |
| Collective communication | Explicitly selected tests in `tests/ut/comm/` with the required devices and communication environment. |
| Performance or memory optimization | Correctness tests and reproducible before/after measurements; use relevant cases in `tests/perf/` or `tests/fuzz/` as appropriate. |
| Build or dependency changes | Rebuild, import the local extension, and run relevant examples in the declared environment. |

For example, run the affected Ascend operator tests, then broaden coverage when the change requires it:

```bash
DEVICE_ID=0 python -m pytest -v tests/ut/test_elemwise.py
DEVICE_ID=0 python -m pytest -v tests/ut/
DEVICE_ID=0 python -m pytest -v tests/st/
```

The unit-test configuration excludes recursive discovery of `comm` and `hccl`. Run communication cases separately.
For the built-in process launcher, select available Ascend devices through `ASCEND_RT_VISIBLE_DEVICES`; for example,
on a machine where devices 0 and 1 are available:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -v tests/ut/comm/test_allreduce.py
```

The [communication fixture](tests/ut/comm/conftest.py) uses `CommScope` outside MPI and `mpi4py` inside an MPI job.
The built-in launcher already creates worker processes. Use the launcher and device count appropriate to the test.
[run_all_test.sh](tests/ut/run_all_test.sh) sets `DEVICE_ID=3` and uses paths relative to `tests/ut/`; check those
assumptions before using it. For changes to the GitHub gate scripts, run their existing tests:

```bash
node --test .github/scripts/ci-label-expiry.test.mjs .github/scripts/reviewer-approval-gate.test.mjs
```

Record the tested commit, commands, results, device model/count, Python and compiler versions, and relevant runtime
versions in the PR. Include CANN and driver versions for Ascend, CUDA and driver versions for NVIDIA GPU, and framework
versions for integration changes. For performance results, include shapes, data types, warm-up and measurement methods.
List unavailable hardware and unrun or skipped tests explicitly; coordinate required validation with maintainers.

## Submit and update a pull request

1. Keep each PR focused on one independently reviewable change. Use a clear commit subject, such as
   `docs: clarify DVM build steps` or `fix: correct workspace size calculation`.
2. Push to your fork and open a PR against the intended branch. Use the
   [default template](.github/PULL_REQUEST_TEMPLATE.md), [English template](.github/PULL_REQUEST_TEMPLATE.en.md), or
   [Chinese template](.github/PULL_REQUEST_TEMPLATE.zh-CN.md). Replace `/kind <label>` with the appropriate kind,
   describe the problem and resulting behavior, and provide actual test results. Link real issues and explain when
   none applies. Complete checklist items truthfully and explain items that are not applicable.
3. Keep the PR in Draft while its design, implementation, or required validation is incomplete. Request review from
   the relevant [maintainers](CODEOWNERS) when ready.
4. Address review feedback and update tests and documentation together. After pushing changes, obtain fresh CI and
   review results for the latest commit, and resolve discussions once their concerns have been addressed.

For GitCode submissions, use the corresponding [templates](.gitcode). If a change is tracked on both platforms,
link the corresponding requests and coordinate updates with maintainers.

## CI, review, and merge

The [DVM gate run #376](https://log-build.mindspore.cn/job/Dvm_Github_Gate/376) passed on 2026-12-23 for
[PR #187](https://github.com/mindspore-ai/dvm/pull/187#issuecomment-7979301224). The run covered the following platforms.

| Backend | Build | Smoke tests |
| --- | --- | --- |
| Ascend | CentOS on AArch64 and x86_64 | Ascend 910B on EulerOS AArch64 |
| NVIDIA GPU | Ubuntu x86_64, CUDA 13.2, PyTorch 2.15.0 and 2.16.0 | Ubuntu x86_64, CUDA 13.2, PyTorch 2.15.0, single and multiple GPUs |

For the separate A100 regression results on both PyTorch versions, see the
[v2.12.0 release](https://github.com/mindspore-ai/dvm/releases/tag/v2.12.0).

The checked-in GitHub workflows implement the following checks. The target branch's
[repository rules](https://github.com/mindspore-ai/dvm/rules) determine which checks and approvals are required.

- **`label-check`:** The [label workflow](.github/workflows/label-check.yml) requires a valid `ci-pipeline-passed`
  or `ci-pipeline-passed-but-overtime` label. Labels expire 24 hours after being added. A new push removes previous
  CI pass labels and requires a fresh result. The overtime label retains the indication of an abnormal duration.
- **`all-reviewers-approved`:** The [review gate](.github/scripts/reviewer-approval-gate.mjs) requires one approval
  when there is one reviewer, or two distinct approvals when there are two or more reviewers. Approvals must apply to
  the current commit, and the author does not count. Outstanding change requests, pending team-review requests, and
  Draft status block the gate. Target branches and automatic merge settings are in the
  [review policy](.github/reviewer-approval-policy.json).
- **Branch rules:** Passing an individual check does not replace the target branch's other requirements. Confirm the
  PR's current checks and review status before requesting a merge.

When validation fails, inspect the failing stage and logs. Address code regressions with the relevant maintainer;
ask CI maintainers to investigate runner, environment, or reporting failures. Request a retest through the repository's
supported process and verify that the result applies to the latest commit. Do not add pass labels manually or disable
checks to make a PR mergeable.

## Compatibility, releases, and follow-up

Use the [release notes](RELEASE.md) to understand version changes, and agree on release targets or backports with
maintainers. For public API, compiler, runtime, or build changes, document compatibility boundaries and any migration
steps. Framework integrations should include a runnable example and results for the exact DVM and downstream versions;
see the [TorchNPU integration guide](docs/pytorch.md).

Track reproducible defects and cross-PR problems in issues. Include environment details, minimal reproductions, and
sanitized logs. Record the root cause, affected and fixed versions, and regression results in the original issue.

### PyTorch maintenance commitment

DVM maintainers commit to maintaining the project and supporting its users for at least 12 months from the date of
its PyTorch Ecosystem application. As PyTorch publishes new stable releases, the maintainers will update the CUDA
extension `torch_dvm` to support the two most recent stable PyTorch releases.

Track each new stable PyTorch release in an issue or PR. For each of the two target versions, install the matching
`torch_dvm` wheel and run `python -m pytest torch/tests -q` from the repository root on a supported NVIDIA GPU.
Record the DVM commit, Python, PyTorch and CUDA versions, GPU model, and wheel installation result. Report how many
tests passed, failed or were skipped. Link the results from the [release notes](RELEASE.md) and identify configurations
that still need validation.

## Technical governance

DVM maintainers decide the project's technical direction and what goes into each release. For a change to a
particular part of the repository, [CODEOWNERS](CODEOWNERS) identifies whom to ask for review. Routine changes
follow the [CI, review, and merge process](#ci-review-and-merge).

Anyone can propose a major design change in a public RFC. If contributors and reviewers disagree, summarize the
alternatives in the RFC and ask the maintainers to decide. The author can also bring the proposal to the core team's
RFC review, held every two weeks. Maintainers seek consensus and record their decision and rationale in the RFC.
If they defer the decision, they record the open questions. [RFC template](.github/ISSUE_TEMPLATE/003-RFC.yml)

Any contributor can propose a maintainer change in a PR that updates `CODEOWNERS`. For a nomination, describe the
candidate's contributions, review work and the paths they would own. GitHub requires code owners to have write
access to the repository. When handing over a path, update its owner. When someone steps down from all maintainer
roles, also add them to the retired committers list. Current maintainers review the PR.

## License

Contributions are made under the repository's [Apache 2.0 license](LICENSE). Preserve required attribution and license
information when adding third-party code, and update the
[third-party notices](Third_Party_Open_Source_Software_Notice) when applicable.
