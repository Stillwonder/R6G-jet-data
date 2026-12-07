# PRF第三代配套数据与代码 V2.0.0

本包对应第三代/V66，整理于2026-12-07，尚未上传或获得新版DOI。
旧版本 DOI：10.5281/zenodo.24359532；集合 DOI：10.5281/zenodo.24359531。
新版本归档完成后，应引用实际的新版本 DOI，不要把旧DOI当成新包的标识。

本包保留当前3027帧、32工况的处理数据、PCA参数、统计复现、6张原图、
直接支撑论文的模型结果及23个参考图件。移除了重复旧版本、旧PCA、开发日志、
旧图提取素材和可重新生成的预览；没有为凑数量删掉有效的敏感性证据。
当前PCA解释率89.56%，不得与旧包约85.82%的参数混用。

英文README给出了逐项定义、复现命令和论文图表对应关系。
使用Python 3.10以上，安装requirements.txt后执行：

```sh
python scripts/reproduce_statistics.py
python scripts/extract_image_features.py
python scripts/reproduce_model_checks.py
python scripts/plot_figures.py
python scripts/reproduce_supplement_checks.py
python scripts/verify_repository.py
```

原图提取默认处理6张已公开图。其余3021张完整调查原图和独立延时原图不随包公开，
向通讯作者合理申请。若原图另行提供，使用extract_image_features.py的--raw-root参数。
默认模型核查读取已存数组；真正重新运行一个参考工况可使用：

```sh
python scripts/reproduce_model_checks.py --fresh-case --output-dir /path/to/new/empty/run
```

一次重算不代表全部模型已重新运行；本包不含多相气泡增长/喷射破碎求解器。
Ba为分割外部面积比例，Bl为连接半展长比例；We_g为几何代理，Fplus为负压力扰动积分分配。
完整字段、处理参数、文件身份和实际验证范围见metadata及validation/report.json。
不随包发布完整论文PDF、私人记录或第三方文献。
