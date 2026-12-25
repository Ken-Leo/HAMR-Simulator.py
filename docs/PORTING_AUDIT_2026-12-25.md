# HAMR 仿真器 C → Python 移植审核与修复验收报告

- 日期：2026-12-25
- Python 仓库：`/Volumes/Elements/HamrSimulator/python_receiver`（基线 `c672e9f`，`main`）
- C 基线：`/Volumes/Elements/HamrSimulator/HamrSimulator.zip` 内的 `HamrSimulator/` 原始源码
- 审核方式：代码对照、单元测试与覆盖率、14 项实验、C 直接编译/运行、C/Python 对拍、AddressSanitizer

## 1. 结论

**初版审核确认原移植不能算作 C 实现的等价移植；修复后，C 端已回到压缩包原始默认配置并只保留有依据的最小修复，Python 端固定种子与自适应流程后通过 246 项测试（含独立 C 验收回归），C/Python 验证扫描达到 4/5 个点一致（其中 3 个点逐位一致，2 个点仅差 1–2 个比特）。**

当前可确认的事实：

- C 原始默认参数已恢复：`SNR={21}`、`MinNumSectors=MaxNumSectors=10`、`SectorLength=4096`、`GPRTarget`、`Viterbi`、`UNCODED=1`。
- 修复后的 C 默认运行：进程退出码 0；`BER(NRZ/VIT)=5.88379e-03`、`BER(NRZI/VIT)=7.13065e-03`、`SER=1.0`、`NumSec=10`、NRZ 错误 241、NRZI 错误 292。ASan 版本同样退出码 0，无 sanitizer 报错。
- `pytest`：**246 passed**；覆盖率 **98%**（1534 statements，37 missing）。
- `experiments/compare_c_python.py`：C 端退出码 0；BER 随 SNR 单调下降；最高 SNR 的 BER 为 0（均满足验收门禁）；C/Python 对拍 **4/5（80%）**。
- **仍未证明等价的范围**：带噪解码后的 BER（目前统计的是检测器输出对比编码后比特）、约束 SOVA 分派、HAMR 完整物理路径的随机数生命周期、以及 20/22 dB 处剩余的 1–2 比特差异。

## 2. C 源码：恢复原始基线并保留最小修复

原始压缩包中的源码存在确定性内存错误，直接运行不可靠（越界写、错误 `sizeof`、未定义行为）。之前的移植过程改动过 C 源码，但也把默认配置改成了验证扫描值，并过度统一了部分 `sizeof`，因此不能直接当作原始参考。本次逐项区分：

### 2.1 已恢复为压缩包默认值

`MagneticDisk.c`：

| 参数 | 之前的改动值 | 恢复后的原始值 |
|---|---:|---:|
| `SNR[]` | `18,20,22,24,26` | `{21}` |
| `MaxNumSectors` | `100` | `10` |
| `MinNumSectors` | `1` | `10` |
| `SectorLength` | `512` | `4096` |

其余原始默认值核对一致：`NumChannelTaps=201`、`NumLPFTaps=201`、`EqualizerType="GPRTarget"`、`NumEqTaps=21`、`NumEqSectors=10`、`GPRTargetLength=5`、`DetectorType="Viterbi"`、`ViterbiDelay=20`、`UNCODED=1`。

### 2.2 保留的最小修复（均为内存安全/确定性错误）

| 文件/位置 | 原始问题 | 修复 |
|---|---|---|
| `MagneticDisk.c:2462-2464, 2724-2726` | 将 `double[2]` 数组地址赋给 `double *`（`&(mp->Hc)` 等） | 改为 `mp->Hc/Mr/S` 数组退化为首元素指针 |
| `MagneticDisk.c:2738-2739` | LCG 种子声明为 `int`，而随机数函数按 `long *` 读写 | 改为 `static long` |
| `MagneticDisk.c:3531-3534` | 判断 `ARModelCoeffFileName`（字符数组）而实际可能失败的是 `fpARModelCoeff` | 改为判断 `fpARModelCoeff == NULL` |
| `MagneticDisk.c:3356` | `void main` | 改为 `int main(int argc, char *argv[])` 并返回 0 |
| `MagneticDisk.c:3697-3701, 4680-4681` | `int **ValidIncomingTrans` 分配为 `1024*sizeof(int*)` 之外的元素类型错误/未释放 | 修正为 `int**` 分配 `sizeof(int*)`，并按元素释放后释放外层 |
| `MagneticDisk.c:3688` | 把 `PRImpResLength` 强制设为 `GPRTargetLength`（5），但 `PRImpRes` 实际 4 项 | 改为 `sizeof(PRImpRes)/sizeof(PRImpRes[0])` |
| `MagneticDisk.c:3351` | `DEBUG 1` 开启调试输出 | 保留 `DEBUG 0`（仅日志开关，不改算法） |
| `CustomDetectors.c` 多处 | 二维 `Path`/`ProbWrongDet` 外层指针数组误用 `sizeof(int/double)`；矩阵/状态数组误用指针大小 | 外层指针数组用 `sizeof(int*)`/`sizeof(double*)`，内层标量数组保持 `sizeof(int)`/`sizeof(double)`；`VS` 用 `sizeof(int)` |

注：`MagneticDisk.c` 恢复为压缩包注释风格；`CustomDetectors.c` 保持原始 CRLF 行尾，最终 git diff 仅包含真实修复行（83 行对 83 行），不再出现整文件行尾噪声。

### 2.3 C 默认运行与 sanitizer 证据

当前工作区源码在临时目录按原默认参数编译运行：

```text
BUILD_EXIT=0 RUN_EXIT=0
NumSectors = 10
CurrentSNR=2.10000e+01 BER(NRZ/VIT)=5.88379e-03 BER(NRZI/VIT)=7.13065e-03 SER=1.00000e+00 NumSec=10 NumNRZBitErr=241 NumNRZIBitErr=292 NumSecErr=10
```

以 `gcc -O1 -g -fsanitize=address -fno-omit-frame-pointer` 重新编译并运行，退出码 0，无 AddressSanitizer 报错。构建仍有原代码注释/优先级警告，但没有编译错误。

## 3. Python 修复内容

### 3.1 随机数与自适应生命周期

- `simulator.py` 在 `run_simulation()` 中只创建一次 `lcg_bits = uniform_random(-500)`、`lcg_noise = uniform_random(-600)`、`CachedGaussian(lcg_noise, single_precision=True)`；自适应阶段只执行一次，所有 SNR 点沿用同一流，与 C 主程序 `j=-1` 后循环的持久状态一致。
- `channel/math_utils.py` 增加 C 风格的 float32 均匀随机数 `uniform_random_c()` 与 `CachedGaussian(..., single_precision=True)`；Box–Muller 的缓存消费方式与 C `static iset/gset` 对齐。默认 `single_precision=False` 仍服务原有测试和公式。
- 每次扇区噪声只用缓存的单个高斯调用序列填充内部噪声区间。
- 通道系数、两处 LPF 与 media-noise 脉冲路径改用 C 的 `#define PI 3.1415926`（`C_PI`）；公开的 `PI` 仍保持 `math.pi` 以兼容既有 API。对应的脉冲中心测试改为对照 C 常量。

### 3.2 自适应、检测与统计

- GPR 目标长度由配置决定（默认 5）；FixedPRTarget 的 LMS 使用与 C 相同的完整 padded 输入/DS 输出和 `MSE <= MIN_MSE` 提前停止规则。
- 主循环使用 C 的停止条件：`num_sectors < max and (num_sectors <= min or num_nrzi_bit_errors <= max_num_bit_err)`。
- 输出同时报告 NRZ BER、NRZI BER（`ber_nrzi`）与按 NRZI 错误判定的 SER；NRZ BER 的分母改为 `num_sectors * sector_length`，不再使用编码后的错误数除以用户长度。
- `experiments/compare_c_python.py` 改为：在同一临时副本中 patching C 验证参数（不改仓库默认值）、解析 C 的 NRZ/NRZI/SER/sector 数、校验 C 进程退出码/BER 单调性/高 SNR 门限、再运行 Python 匹配配置并逐点比较。
- 新增 `tests/test_c_validation.py`：以子进程运行可复现的对拍/验收脚本，断言 C 进程退出码 0、BER 随 SNR 严格下降、最高 SNR 的 BER < 1e-2，以及 Python 端达到既有容差内的 4/5 匹配。

### 3.3 仍未解决的边界

- `decoded`/`invalid_cw` 仍未纳入带噪 BER 统计，当前是检测器输出相对编码后比特的检测 BER。
- 编码模式下的约束 Viterbi/SOVA 分派仍与 C 当前活跃主路径（`UNCODED=1`）不同；SOVA 仍回退到 classical SOVA。
- `FullHamrChannel` 每次调用仍以固定种子重建内部 HAMR RNG；C 的 `Microtrack` 使用持久 `static` 状态；`sigma_jitter` 等开关也未全部透传。默认配置不启用这些路径，因此本次对拍未覆盖。
- GPR 验证扫描中 20 dB、22 dB 处 Python 与 C 仍有 1–2 个 NRZI 比特差异（见下表），原因是浮点求和/误差传播，不能宣称为全模式逐位等价。

## 4. 验证结果

### 4.1 C 端验证扫描（临时副本 patch，不污染原始默认）

| SNR (dB) | C BER(NRZ/VIT) | C BER(NRZI/VIT) | C NRZ 错误 | C NRZI 错误 | C sectors |
|---:|---:|---:|---:|---:|---:|
| 18 | 0.062500 | 0.099804 | 64 | 102 | 2 |
| 20 | 0.022135 | 0.037834 | 68 | 114 | 6 |
| 22 | 0.004060 | 0.005459 | 79 | 104 | 38 |
| 24 | 0.000176 | 0.000274 | 9 | 14 | 100 |
| 26 | 0.000000 | 0.000000 | 0 | 0 | 100 |

C 验收门禁：进程退出码 0；BER 序列 `0.0625, 0.0221354, 0.00406044, 0.000175781, 0` 单调不增；最高 SNR BER `0 < 1e-2` → PASS。

### 4.2 C/Python 对拍（GPRTarget、Viterbi、Longitudinal、无编码、18–26 dB）

| SNR | C BER(NRZ) | Python BER(NRZ) | C NRZI | Python NRZI | C/Python sectors | 判定 |
|---:|---:|---:|---:|---:|---:|---|
| 18 | 0.062500 | 0.062500 | 102 | 102 | 2 / 2 | BIT-EXACT |
| 20 | 0.022135 | 0.022461 | 114 | 116 | 6 / 6 | CLOSE（+2 NRZI） |
| 22 | 0.004060 | 0.004009 | 104 | 106 | 38 / 38 | CLOSE（+2 NRZI） |
| 24 | 0.000176 | 0.000176 | 14 | 14 | 100 / 100 | BIT-EXACT |
| 26 | 0.000000 | 0.000000 | 0 | 0 | 100 / 100 | BIT-EXACT |

匹配分数 **4/5（80%）**。18/24/26 dB 的 sector 数、NRZ/NRZI 错误数完全一致；20/22 dB 的 sector 数一致，NRZI 错误各多 2 个，对应 BER 差约 3.3e-4 和 3.2e-5。

### 4.3 测试与覆盖率

- `.venv/bin/python -m pytest -q`：**246 passed**（包括新增的 C 浮点 RNG/缓存行为、NRZI 统计回归和独立 C 验收回归测试）。
- `pytest --cov=. --cov-report=term`：**98%**（1534 statements，37 missing）。
- 14 项实验套件在隔离副本中重新运行：**14/14 PASSED**，总耗时 76.5 s。Exp14 的三组零噪声编解码恒等均为 `errors=0, invalid_cw=0`；这是无损编解码恒等检查，不等价于带噪全链路。

## 5. 快速复现

```bash
cd /Volumes/Elements/HamrSimulator/python_receiver

# 单元测试与覆盖率
./.venv/bin/python -m pytest -q
./.venv/bin/python -m pytest -q --cov=. --cov-report=term

# 仅重跑 C 验证回归（内部调用完整 C/Python 验收脚本）
./.venv/bin/python -m pytest -q tests/test_c_validation.py

# C/Python 对拍（自动校验 C 验收门禁）
./.venv/bin/python experiments/compare_c_python.py

# 14 项实验
./.venv/bin/python experiments/run_experiments.py
```

C 默认源码编译验证应在临时目录复制 `MagneticDisk.c`、`CustomDetectors.c`、`DecodingFunctions.c`、`EncodingFunctions.c`、`MagneticDisk.h`、`*.dat` 后进行，以免覆盖仓库内生成文件；原始基线压缩包为 `HamrSimulator.zip`，`MagneticDisk.c` 原始 SHA-256 为 `629089fbe486efeafe7d7e1b866ccbbd07e8228547b994164ea50ccb769b503d`。
