# Auto-Glass · 眼轴变化建模与视觉交互原型

**智能眼镜与混合现实示教 · 算法开发 · 2025.03–05**

在智能眼镜项目中，我设计了利用眯眼程度估计佩戴者与目标之间距离的算法，为混合现实中的三维手势示教提供距离信息。项目形成了一项发明专利成果。

这里公开的是相关的眼部特征模拟与建模原型。[模拟数据生成脚本](facialdetect3/processdata.py) 从设定的阅读距离与疲劳程度生成眼部特征。要从这些特征反推真实距离，还需要独立的标定与验证。完整的测距和 MR 示教系统未在本仓库发布。

For the wider smart-glasses project, I designed a distance estimator based on the wearer’s squint for mixed-reality gesture instruction. This repository demonstrates eye-feature simulation, regression and video overlays. The full ranging and MR system remains unpublished.

## 公开原型

Auto-Glass 探索智能眼镜场景下的三个问题，包括如何表示不同年龄组的眼轴长度日内变化，如何分析模型对环境和行为特征的依赖，以及如何把回归输出叠加到视频画面上。

**项目使用模拟数据。** 当前结果仅用于验证建模和交互流程。屏幕上的预测值无法替代眼部测量，不能用于诊断、筛查或制定干预方案。

## 三条实验路线

| 入口 | 输入与方法 | 输出 |
| --- | --- | --- |
| [日内变化](axiallength1/function.py) | 编码年龄组并按小时提取时间特征，用随机森林回归 | 眼轴长度（AL）预测、分年龄组曲线和交互查询 |
| [影响因素分析](factors2/svmmodel.py) | 从模拟表格构建四个特征，用 RBF 核支持向量回归（SVR）拟合眼轴变化量 | MAE、R² 和 SHAP 特征贡献图 |
| [视频交互原型](facialdetect3/facedetect.py) | OpenCV 视频画面、模拟人脸位置、模拟环境与面部特征、两条 SVR 管线 | 眼轴长度（AL）与晶状体厚度（LT）的叠加显示设计 |

已有的六组示例曲线可在 [imgs/](imgs/) 中浏览。日内模型的目标是眼轴长度，因素模型的目标是相对基线的变化量 `Delta_AL_mm`，比较两个模块时请区分目标变量。

## 快速开始 · 无需摄像头

建议先复现影响因素分析。在独立的 Python 环境中执行以下命令，工作目录保持在仓库根目录。

```bash
git clone https://github.com/chenwudao/Auto-Glass-Model.git
cd Auto-Glass-Model
python -m pip install numpy pandas scikit-learn matplotlib shap
python factors2/svmmodel.py
```

脚本直接读取仓库中的 [integrated_eye_data.csv](factors2/integrated_eye_data.csv)。它按五行窗口计算瞳孔直径均值，与光照强度、环境评分和认知负荷一起作为模型输入。按年龄组分层切分训练集和测试集后，终端会先打印 MAE 和 R²，再计算 SHAP 图。特征贡献说明模型如何利用模拟输入，不能据此推断因果关系。

如需了解数据生成方式，可阅读 [dataintegrate.py](factors2/dataintegrate.py)。该脚本还需要 `imbalanced-learn`，会将同名 CSV 写入当前工作目录。阅读和分析随仓数据无需重新生成文件。

## 其他模块与已知限制

### 年龄组曲线

[aldataop.py](axiallength1/aldataop.py) 在被导入时生成模拟样本，并向固定的绝对路径写出 CSV。首次运行前，请在本地副本中将末尾的导出目标改成可写的新文件，或跳过这次导出。[function.py](axiallength1/function.py) 直接使用内存中的 `simulated_data`。

```bash
python axiallength1/function.py
```

脚本会将曲线写到 `imgs/`，同名图片可能被覆盖。按提示输入列出的年龄组和 `HH:MM:SS` 格式的时间即可查询，模型使用其中的小时。神经网络方向的探索见 [nerturalstudy.py](axiallength1/nerturalstudy.py)。

### 视觉演示

- [实时画面](facialdetect3/facedetect.py) 额外依赖 `opencv-python` 和 `seaborn`。视频来自摄像头，检测框、环境读数和眼部特征由模拟函数生成。当前训练保存为 `pipeline_al`、`pipeline_lt`，预测代码却引用了未定义的 `al_predictor_pipeline`、`lt_predictor_pipeline`，需先在本地统一变量名。画面中的 `NaN` 表示预测未完成。
- [单图示例](facialdetect3/demo_detect_and_predict.py) 额外依赖 `opencv-python` 和 `ultralytics`。从根目录使用时，权重路径应指向 `facialdetect3/yolov8n.pt`。示例用通用目标检测框和模拟特征展示流程，数值来自示例公式。
- 相关材料见 [技术介绍](facialdetect3/算法技术.pptx) 和 [项目工作总结](facialdetect3/项目工作总结.docx)。

## 未来发展方向

1. 探索与智能眼镜、台灯等硬件的集成，并用独立数据验证实际测量精度。
2. 比较深度学习与现有回归模型的预测误差。
3. 增加多语言界面。
4. 开发移动端演示应用。
5. 探索云端数据分析与可视化。

## 使用说明

本项目供研究和学习参考。按项目原有说明，请勿用于商业用途。

**Auto_Glass 项目团队**
