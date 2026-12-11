# Windows environment diagnosis

## Windows retest, 11 December 2026

After the user changed Smart App Control, Windows reported `VerifiedAndReputablePolicyState=0`. The previously blocked scikit-learn and NVTX extensions imported successfully in the same Python 3.14.3 project environment.

Loading the released LimiX-2M weights then exposed a separate compatibility issue. The packaged 2.0 loader expected a configuration field called `tf_mlp_layer_type` that is absent from the checkpoint. The project now verifies the checkpoint and pairs it with the official CPU-compatible source revision. The local rerun completed all 30 model and property evaluations. [Official LimiX CPU revision](https://github.com/limix-ldm-ai/LimiX/commit/98f5b556713cdea318e40cd37f50f002755f9283)

## Initial diagnosis, 10 December 2026

| Item | Observed |
|---|---|
| System and launcher | 64-bit CPython 3.14.3 at `C:\Python314\python.exe`; the legacy `py --list-paths` showed only 3.14 |
| Project interpreter | `.venv\Scripts\python.exe` reports 3.14.3 and uses `%LOCALAPPDATA%\Python\pythoncore-3.14-64` as its base |
| Native ML packages | scikit-learn 1.10.0, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0+cpu, TabM 0.0.3 and official ldm-limix 2.0.0 |
| Dependency resolution | `.venv\Scripts\python.exe -m pip check` reported no broken requirements |
| Enforcement | Microsoft-Windows-CodeIntegrity/Operational event 3077 under policy `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. Event 3099 names `VerifiedAndReputableDesktop`, version `27555.1000.240208`. `VerifiedAndReputablePolicyState` was `1` (Smart App Control enforcement). `CiTool -lp -json` returned access denied in the current session. |

## Confirmed blocked binaries

| Location | Effect |
|---|---|
| `.venv\Lib\site-packages\sklearn\metrics\_pairwise_distances_reduction\_argkmin.cp314-win_amd64.pyd` | Recorded at 21:42:46 and earlier. A top-level import passed once, but a subsequent Random Forest attempt reproduced the block. |
| `.venv\Lib\site-packages\sklearn\preprocessing\_target_encoder_fast.cp314-win_amd64.pyd` | Recorded at 22:02:34 and on retest. Blocks the Elastic Net pipeline and can block the Random Forest dependency graph. |
| `.venv\Lib\site-packages\nvtx\_lib\lib.cp314-win_amd64.pyd` | Recorded at 22:02:37. Blocks import of the official LimiX predictor. |
| `%USERPROFILE%\Downloads\Biodiesel_Intelligence_Codex_Starter\biodiesel-intelligence\backend\.venv\Scripts\pip.exe` | Earlier event at 13:18:33 under the same policy. The integrated project uses the working `python -m pip` module entry point. |

The events identify Smart App Control enforcement through Windows Code Integrity. Official Windows wheels for the installed native packages resolved on 3.14.

Microsoft documents that Smart App Control has no per-app exception. For local execution under this policy, request an applicable signed or trusted distribution from the package publisher or use an administrator-approved research host that permits the official wheel dependencies. Ask a Windows administrator to inspect these exact event 3077 records if your organization also manages App Control policy. Use the Colab workflow for an isolated Linux execution path.

- [Microsoft Smart App Control FAQ](https://support.microsoft.com/windows/what-is-smart-app-control-285ea03d-fa88-4d56-882e-6698afdb7003)
- [Microsoft Smart App Control test and event guidance](https://learn.microsoft.com/windows/apps/develop/smart-app-control/test-your-app-with-smart-app-control)

## Rerun the diagnosis

```powershell
py --list-paths
Get-Content .venv\pyvenv.cfg
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "from sklearn.compose import ColumnTransformer"
.\.venv\Scripts\python.exe -c "from ldm_limix import LimiXPredictor"
.\.venv\Scripts\python.exe -c "from limix_runtime import predictor_for_2m; predictor_for_2m()"
Get-WinEvent -FilterHashtable @{LogName='Microsoft-Windows-CodeIntegrity/Operational';Id=3077,3099} -MaxEvents 30 |
  Select-Object TimeCreated, Id, Message
```
