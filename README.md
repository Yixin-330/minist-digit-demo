# MNIST课程作业：公网部署包

## 当前交付状态

本目录是独立的部署材料，不是已经上线的网站。实际公网URL须在托管平台部署成功后获取，不能把示例地址写成已发布地址。

保留原上传界面、图片处理和固定VGG 10模型。页面文字仅将“本地服务处理”等提示改为适合公网使用的说明。原项目代码、模型权重、历史实验和测试方案不修改。

只做已训练模型的CPU推理，不需要MNIST训练、验证或测试数据；包内不包含训练入口、数据集、组员文件和其他实验权重。上传图片在应用内存中处理，本应用不主动持久保存图片。

## 低成本方案与限制

建议先尝试Render的Free Web Service，并选择Docker部署。不要选择Static Site，因为本项目需要Python模型推理接口。

- 平台会为Web Service提供onrender.com子域名，电脑关机不影响云端运行。
- Free服务空闲15分钟会休眠，下次访问通常约需一分钟唤醒；这是平台加载页，不是本地电脑必须开机。
- Free实例当前为0.1 CPU、512MB内存，并有免费时数、流量和构建额度；不能保证本项目部署后一定不超内存。必须查看实际云端日志，并实测图片上传及服务重启。
- 免费服务没有持续可用性保证。若老师要求随时立即进入页面，应选择不休眠的实例；费用由账号持有人另行确认，不在本包中自动购买。
- 从教师实际使用的网络和手机移动网络检查访问情况；某一网络可访问不代表所有校园网络均可访问。

官方资料：

- https://render.com/docs/free
- https://render.com/docs/docker
- https://render.com/docs/web-services
- https://render.com/docs/blueprint-spec

## 方式一：Render手动创建服务

1. 注册或登录自己的GitHub和Render账号。
2. 在GitHub新建单独仓库，将本目录中的文件上传到仓库根目录；不要上传整个课程文件夹或仅上传ZIP。Dockerfile和README.md应直接位于仓库根目录。
3. 检查vgg_outputs/vgg_10/best.pt已经上传。该文件约2.44MB，必须是完整权重，而不是Git LFS指针文本。
4. Render中选择New > Web Service，连接该仓库。
5. Language选择Docker；Dockerfile Path为./Dockerfile；实例选择Free。
6. Advanced中的Health Check Path填/health；PORT环境变量可填10000，入口也有10000默认值。
7. 创建服务，等待镜像构建和健康检查通过。查看日志中的Ready、Serving等记录。
8. 打开平台实际分配的网址，先验证/health返回status=ready，再验证页面和图片识别。不要仅凭部署状态判定验收完成。

服务使用Dockerfile中的CMD，无需再填写python app.py作为启动命令。后者是原本仅监听本机的开发入口。

## 方式二：Render Blueprint

仓库根目录已提供render.yaml。也可在Render选择New > Blueprint，连接同一仓库，查看生成的服务配置，确认plan为free后创建。平台要求认证或变更套餐时，以账号页面显示的条款为准，不自动升级。

## 镜像和服务入口

Docker使用Python 3.11、PyTorch 2.9.1 CPU版及Waitress。与原训练Windows/CUDA环境不同，不宣称推理输出逐位相同；应通过功能验收确认预测和预处理符合预期。

serve.py读取平台PORT，监听0.0.0.0，并在开始接受请求前校验、加载模型。/health可检查模型编号、第20轮及权重SHA256。

固定权重SHA256：

9a59b3e4da003040fad0d7663d419f639caa1d4997b17202ef49328b0bac45c4

如有Docker，可在本目录自行验证（不触发模型训练）：

```powershell
docker build -t mnist-course-demo .
docker run --rm -p 10000:10000 mnist-course-demo
```

随后打开http://127.0.0.1:10000/。退出容器后本地端口关闭，不影响已经独立部署的云端服务。

## 提交前公网验收

- [ ] HTTPS公网地址能够在未登录Render/GitHub的无痕浏览器中打开。
- [ ] 使用手机移动网络，或另一台不同网络的电脑，打开同一地址。
- [ ] /health返回ready，model.id为vgg_10，epoch为20，SHA256与本文件一致。
- [ ] 上传samples/digit_7_white.png，预处理可见，预测为7。
- [ ] 上传samples/digit_7_black.png，预处理可见，预测为7。
- [ ] 空白或无效图片能显示错误提示，而不是使服务退出。
- [ ] 停止自己的本地演示服务，并关闭本地电脑后，云端仍可访问。
- [ ] 空闲超过15分钟后重新打开，确认唤醒后仍可完成识别。
- [ ] 查看日志，确认没有内存不足、重启循环、权重缺失和接口500错误。
- [ ] 在报告中记录真实URL、模型版本及预计保留到的日期，不删除服务直至成绩确认。

以上是合成图片的功能检查，不是重新评估MNIST测试集，不计入数据集准确率。

## 提交说明模板

在线演示地址：【部署成功并验收后填写实际HTTPS网址】

使用方式：打开网页，上传背景简洁、仅含一个0～9数字的PNG或JPG图片，点击“识别数字”，查看预测结果、模型概率和预处理图片。固定模型为VGG 10，第20轮，CPU推理。

如采用免费休眠实例，可补充：首次打开可能需要约一分钟唤醒，请等待平台加载完成后再进行识别。

预计保留至：【填写覆盖教师批改期的日期】。
