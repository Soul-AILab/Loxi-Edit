# Loxi-Edit 本地演示

从项目根目录启动（使用能运行 `eval_loxi_edit.py --mxfp8 --fuse_qkv` 的现有推理环境）：

```bash
pip install -r demo/requirements.txt
USE_TRT_ENCODER=0 USE_TRT_DECODER=0 python -m demo.server --ckpt_dir Loxi-Edit
```

`--ckpt_dir` 后填写实际权重目录，可使用相对或绝对路径；命令行参数优先于 `DEMO_CKPT_DIR`，均未指定时使用项目根目录下的 `Loxi-Edit`。

服务默认启用 **HTTPS** 并监听 `0.0.0.0:7860`。在目标服务器运行上面的命令后，访问 **https://YOUR_SERVER_IP:7860/**（注意是 `https://`）。无需额外提供 HTTPS 参数。

启动时优先复用 `demo/runtime/tls` 中的证书，其次查找原应用目录 `rv2v_web` 中常用位置的已有证书；没有找到时，使用系统 openssl 自动生成一次并保存在 `demo/runtime/tls/cert.pem`、`key.pem`，后续启动复用。私钥文件权限为 600，不写入源码。

自动生成的证书覆盖 localhost、服务器本机 IP 和主机名。如果访问地址是网关映射地址，首次生成时可用 `--cert-host YOUR_SERVER_IP` 额外加入证书。使用自签名证书时需要让浏览器信任该证书；摄像头需要 HTTPS 安全上下文。

也可显式复用之前的证书：

```bash
python -m demo.server --ckpt_dir Loxi-Edit \
  --ssl-certfile /path/to/existing-cert.pem \
  --ssl-keyfile /path/to/existing-key.pem
```

`--host` / `--port` 优先于 `DEMO_HOST` / `DEMO_PORT`。如果已有反向代理负责 HTTPS，可添加 `--no-https --host 127.0.0.1`，由反向代理继续处理证书。与原服务同时运行时，可用 `--port 7861` 避免端口冲突。

上传图片后，左栏展示“参考角色图片”。上传图片仅在本地校正方向并保存成 RGB PNG，不改变图像内容，直接作为推理参考。开启摄像头即可录制，点击“生成”结束录制并提交；关闭摄像头会释放设备并保留录像，图片与模型就绪后可再点击“生成”。最长录制 5 分钟，24 fps、768×576，视频上传上限 512 MiB。右侧以 8:3 展示左右拼接结果，左边采集视频、右边生成视频。

`resident_engine.py` 直接读取根目录 `eval_loxi_edit.py`，以 AST 将其现有脚本划分为一次性初始化、每次输入准备和单次生成。原入口和 `rv2v_web` 不修改。初始化参数等价于：

```bash
USE_TRT_ENCODER=0 USE_TRT_DECODER=0 python eval_loxi_edit.py \
  --height 576 --width 768 --ckpt_dir Loxi-Edit \
  --video INPUT.mp4 --image REFERENCE.png --output OUTPUT.mp4 \
  --mxfp8 --fuse_qkv --once
```

模型、编译对象和 KV 缓冲常驻同一个 GPU 工作线程；每次任务清空 KV/VAE 时序缓存，重置随机种子。分块解码结果移至 CPU 后拼接，避免整段生成视频累积占用 GPU 显存。首次任务需完成懒编译，首次遇到新时序形状也可能额外编译。不要启用热重载或多个服务器 worker，以免重复加载模型。后续原入口结构改变且无法分段时，适配器会明确报错。

依赖包括原项目的 CUDA、MXFP8、模型模块、`replace.npz`、`Loxi-Edit/high_noise_model`、`Loxi-Edit/low_noise_model`、`Loxi-Edit/Wan2.1_VAE.pth`，以及带 libx264 的 ffmpeg。演示目录不复制模型、历史上传文件或原服务运行数据。

可配置环境变量：

- `CUDA_VISIBLE_DEVICES`：默认 `0`。
- `DEMO_CKPT_DIR`：未传 `--ckpt_dir` 时使用；默认项目根目录下的 `Loxi-Edit`。
- `DEMO_HOST` / `DEMO_PORT`：默认 `0.0.0.0:7860`。
- `DEMO_SSL_CERTFILE` / `DEMO_SSL_KEYFILE`：已有 HTTPS 证书与私钥路径，命令行参数优先；兼容 `RV2V_SSL_CERTFILE` / `RV2V_SSL_KEYFILE`。
- `DEMO_DATA_DIR`：默认 `demo/runtime`，保存图片、归一化采集视频和结果。
- `DEMO_SKIP_MODEL=1`：仅检查网页服务，不加载模型，不支持视频生成。

服务默认通过 HTTPS 直接访问。如需通过本机 localhost 的 HTTP 连接访问，可在服务器启动时添加 `--no-https --host 127.0.0.1`，再在自己的电脑建立 SSH 隧道：

```bash
ssh -L 7860:127.0.0.1:7860 用户名@GPU服务器
```

任务状态保存在内存中，重启后失效；历史文件不自动清理。服务默认监听所有网卡，适合可信网络使用。完整 5 分钟视频仍需相应的主机内存和处理时间。

验证命令：

```bash
python -m pytest -q demo/test_server.py demo/test_resident_engine.py demo/test_https.py
node --check demo/static/app.js
```

接口测试使用模型替身并执行真实 ffmpeg 转码；当前默认 Python 缺少 MXFP8 所需的 `lightx2v_kernel`，尚未执行真实 GPU 推理。

依赖导入顺序与原入口一致：先导入 `torch` 加载 PyTorch 共享库，再由原入口的 `mxfp8_gemm.py` 导入 CUDA 扩展。不要在 `torch` 之前预先导入 `lightx2v_kernel`，否则可能出现 `libtorch.so: cannot open shared object file`。
