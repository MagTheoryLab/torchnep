# GPUMD c516 磁势

使用 [nep.in](nep.in) 训练：

```python
from torchnep import train_nep
train_nep("nep.in", "train.xyz", output_dir="output")
```

磁模型使用 `model nep_spin`、`spin_version 1`。默认 C3/L2/O2/SOC，
本例有 30 个结构坐标和 34 个磁坐标。非 SOC 同配置有 31 个磁坐标。
`spin_n_max` 为 0–8，对应 1–9 个磁性径向通道，`spin_l_max` 为 0–4，`spin_order` 为 1–4。
最高支持 236 个磁坐标和 339 个总坐标。
[独立 GPUMD c516 数值基准](../../tests/data/spin_c516/README.md)记录了基准提交和覆盖范围。

每个有序元素对和压缩通道在 spin cutoff 下使用独立径向系数，再经路径权重和中心
primitive 混合构建张量密度。SOC 使用实 CG 耦合；非 SOC 保留空间与自旋
乘积扇区。输出包括局域偶数阶标量、偶标量密度以及各扇区的归一化平方范数。
阶数控制 primitive 的自旋多项式次数，不是能量的体阶，也不保证通道前缀。

`spin_type Fe` 表示只有 Fe 有独立自旋；其它元素输入自旋按零处理，仍提供几何
环境。`spin_basis_size` 默认跟随结构角向 `basis_size`，可独立设为 0–12。
`spin_cutoff` 默认跟随结构径向 cutoff，可按元素设置，不能超过结构径向 cutoff。
零自旋时保留 degree-zero 几何通道；自旋导数仍有限。

结构和磁坐标进入同一个元素条件化标量能量 ANN，F、virial、mforce、torque
都是它的导数。训练从第一个 epoch 起使用全部配置；Stage 2 和响应组是训练
语义。磁 scaler 为 `1/max(RMS, range, 1)`，不平移，默认由模型的实际初始参数统计。
在 `nep.in` 设置 `use_gpumd_qscaler 1`，或在 Python 传入 `use_gpumd_qscaler=True`，
可使用 GPUMD c516 的固定描述符参考。该参考仅用于计算 scaler，训练使用 TorchNEP 的
参数初始化和优化器。

模型导出为 c516 named-block 格式，包含 `@ parameters` 和 `@ q_scaler`。
Sai 的 `gpumd/c516` 安装 `017f844` 可读取无墙势文件。带墙势文件使用
[GPUMD 上游合并的单行 `spin_wall` 格式](https://github.com/brucefan1983/GPUMD/pull/1926)，
需要包含该实现的 GPUMD 构建。墙的阈值、单位和自动取值见[主文档](../../README.md#model-architecture-gpumd-compatible)。
TorchNEP 的 `.pt` 用于微调和续训。续训要求当前模型架构、训练日程和数据指纹匹配。

## 受控响应结构

在 `nep.in` 设置 `stage2 1`、正的 `lambda_spin_response` 和目标类型。
把完整响应组放在 `train.xyz` 同目录下的 `response.xyz`，按下表准备数据。

| `spin_response_target` | 监督量和数据 |
|---|---|
| `mforce`（默认） | rotation 组，每组至少三个不同角度。由最终 DFT spin 推导切向，拟合磁力生成元的组均值与组内形状 |
| `energy` | energy 或 rotation 组，每组至少两帧。按 `spin_response_energy_scale` 拟合中心化的每原子能量差 |
| `both` | rotation 组，同时拟合能量差和磁力生成元 |
| `contrast` | 按带符号系数构造观测量，提供该观测量的标签，例如能量、广义力、压力或扭矩斜率 |

`mforce`、`energy`、`both` 的响应文件需要有限的 E/F/spin/MF 标签，
virial 可省略。完整字段、单位和示例见[响应输入说明](RESPONSE_TARGETS.md)。

普通训练按 `batch` 采样，响应训练按完整组调度。普通训练集用于拟合
能量基准和描述符 scaler。使用 `valid_file` 或 `valid_ratio` 时，
验证集需含同一目标类型的独立响应组。ratio 划分时组和 profile 整体进入一个集合，
`response.xyz` 专用于训练。文件指纹和数据划分纳入续训检查。
`loss.out` 用 `response_loss` 和 `response_loss_test` 记录响应指标，
Stage 2 的模型选择纳入加权响应损失。

受控扫描可以用同几何下的相对转角测试交换响应，用相反旋向测试手性响应，
用整体旋转测试各向异性，并在不同应变或体积重复同一自旋扫描以测试磁弹响应。
最终验收应保留独立的基础结构或晶胞扫描，并检查目标响应切片和常规 E/F/virial/MF 误差。

## 数值健康证书

`benchmark_production_response_toy.py` 的每个 sealed run 都在
`result.json` 写入 `health`：

- 完整训练分布和 sealed blind 扫描子集各自在 q-scaler 前后的 SVD、
  有效秩、恒定列和条件数；
- O1/O2/O3 增量 sector 各自的 SVD；
- 描述符对位置、自旋和各向同性应变的有限差分 Jacobian SVD；位置
  Jacobian 同时报告原始谱和商去三维整体平移零模后的谱；
- 各 sector 对位置、自旋和应变的导数 RMS，暴露失活通道；
- E 对位置、自旋和应变导数与 F/MF/virial 的独立 FD 闭合；
- 正常、近零和严格零磁矩下的有限性与严格零退化；
- `loss.out` 的非有限数检查。

`analyze_production_response_toy.py` 跨 variant 和 seed 汇总最坏导数
误差、满秩状态、条件数、最小 sector 响应及训练有限性。该证书只
对实际采样的数据分布成立；不能把一次 toy 满秩外推成任意 DFT
数据集都满秩。

响应 benchmark 只有两个语义互斥的 variant：`standard` 使用普通
E/MF 监督，`generator` 在完全相同的 E/MF 数据上额外启用 rotation
生成元监督。`--lambda-m` 和 `--stage2-lambda-m` 显式控制普通磁力
权重，用于检验生成元的定向重加权能否被简单提高全局 MF 权重替代。
健康证书同时报告生成元算子的局部二次度量：在完整 MF 标签已经存在
时，生成元是这些标签的线性组合，严格观测秩增益应为零；其可能收益
只能来自目标响应子空间的定向条件化，不能写成新增标签信息或恢复
严格零空间。
内部的 `--generator-weight` 只用于这项科研 trade-off 扫描；它不是
新的 `nep.in` 用户参数。
当前内部默认权重为 0.1。它来自 noisy toy 的多 seed Pareto 扫描；
`stage2_lambda_m=10` 在该数据上能同时保持普通 MF 与定向响应，但这个
数值依赖标签尺度和噪声，不能作为所有 DFT 数据集的固定默认值。

## 当前不纳入生产面的策略

- 额外线性响应 head 和最小二乘 warm-start；
- freeze/unfreeze 的实验分支；
- 写死 J、D 或某种 DMI 形式的输出 head；
- 未经真实数据 gate 的双网络零磁态 residual；
- 描述符内部 block 开关和 campaign 专用 callback。
