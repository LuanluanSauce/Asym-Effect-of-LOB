# 订单簿互动教学网页

给导师或同事预览：下载 [`dist/index.html`](dist/index.html)，用 Chrome、Edge 或 Firefox 打开即可。它是单文件离线网页，图片、图表和交互脚本已嵌入，不需要行情文件或安装依赖。GitHub 的代码浏览页只显示 HTML 源码；请下载后在浏览器中打开。

公开版的订单/成交小表全部是明确标注的**教学构造**。网页包含研究汇总数值、已公开的结果图片和源码摘录，但不包含真实逐笔委托/成交、完整行情、Parquet/CSV、访问凭据或原始数据文件。

`template.html`、`journey.html`、`stage_notes.html`、`visual_examples.html` 是页面源码；`build.py` 从本地研究源码和未公开的汇总产物重建页面，因此公开仓库缺少私有数据/产物时不能直接重新构建。`package.json` 和 `package-lock.json` 只为浏览器验收测试 `verify.mjs` 提供 Playwright 版本锁定，观看网页不需要 Node.js。
