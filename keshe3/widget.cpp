#include "widget.h"
#include "ui_widget.h"

#include "opencv2/opencv.hpp"
#include <QTimer>
#include <QPixmap>
#include <QMessageBox>
#include <QFileDialog>
#include <QDateTime>
#include <QDebug>
using namespace cv;
using namespace std;

// 帧率控制常量 (~30fps)
static const int FRAME_INTERVAL_MS = 33;

Widget::Widget(QWidget *parent)
    : QWidget(parent)
    , ui(new Ui::Widget)
{
    ui->setupUi(this);

    // 应用现代化 QSS 样式
    QString styleSheet = R"(
        /* 主窗口背景 */
        QWidget {
            background-color: #2d2d2d;
            color: #e0e0e0;
            font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
            font-size: 12px;
        }

        /* 分组框样式 */
        QGroupBox {
            background-color: #363636;
            border: 1px solid #4a4a4a;
            border-radius: 8px;
            margin-top: 12px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 12px;
            padding: 0 8px;
            color: #4ecca3;
        }

        /* 按钮样式 */
        QPushButton {
            background-color: #4a4a4a;
            border: none;
            border-radius: 6px;
            padding: 8px 16px;
            color: #e0e0e0;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #5a5a5a;
        }
        QPushButton:pressed {
            background-color: #3a3a3a;
        }
        QPushButton#pushButton {
            background-color: #4ecca3;
            color: #1a1a2e;
        }
        QPushButton#pushButton:hover {
            background-color: #5fd9b0;
        }
        QPushButton#pushButton_2 {
            background-color: #ff6b6b;
            color: #1a1a2e;
        }
        QPushButton#pushButton_2:hover {
            background-color: #ff8585;
        }
        QPushButton#btnRecord {
            background-color: #e94560;
            color: white;
        }
        QPushButton#btnRecord:hover {
            background-color: #f05575;
        }
        QPushButton#btnCapture {
            background-color: #0f3460;
            color: white;
        }
        QPushButton#btnCapture:hover {
            background-color: #1a4a7a;
        }

        /* 下拉框样式 */
        QComboBox {
            background-color: #4a4a4a;
            border: 1px solid #5a5a5a;
            border-radius: 4px;
            padding: 6px 12px;
            min-height: 20px;
        }
        QComboBox:hover {
            border-color: #4ecca3;
        }
        QComboBox::drop-down {
            border: none;
            width: 24px;
        }
        QComboBox::down-arrow {
            image: none;
            border-left: 5px solid transparent;
            border-right: 5px solid transparent;
            border-top: 6px solid #4ecca3;
            margin-right: 8px;
        }
        QComboBox QAbstractItemView {
            background-color: #4a4a4a;
            border: 1px solid #5a5a5a;
            selection-background-color: #4ecca3;
            selection-color: #1a1a2e;
        }

        /* 滑块样式 */
        QSlider::groove:horizontal {
            border: none;
            height: 6px;
            background: #4a4a4a;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #4ecca3;
            width: 16px;
            height: 16px;
            margin: -5px 0;
            border-radius: 8px;
        }
        QSlider::handle:horizontal:hover {
            background: #5fd9b0;
        }
        QSlider::sub-page:horizontal {
            background: #4ecca3;
            border-radius: 3px;
        }

        /* 输入框样式 */
        QLineEdit {
            background-color: #4a4a4a;
            border: 1px solid #5a5a5a;
            border-radius: 4px;
            padding: 6px 10px;
        }
        QLineEdit:focus {
            border-color: #4ecca3;
        }

        /* 复选框样式 */
        QCheckBox {
            spacing: 8px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border-radius: 4px;
            border: 2px solid #5a5a5a;
            background-color: #4a4a4a;
        }
        QCheckBox::indicator:checked {
            background-color: #4ecca3;
            border-color: #4ecca3;
        }

        /* 标签样式 */
        QLabel {
            color: #e0e0e0;
        }
    )";
    this->setStyleSheet(styleSheet);
    //
    timer = new QTimer(this);
    currentMode = NORMAL;  // 初始化为原始图像模式
    frameCount = 0;
    currentFps = 0.0;
    paramValue = 15;  // 默认参数值
    cameraIndex = 0;  // 默认摄像头
    frameWidth = 640;
    frameHeight = 480;

    // 加载人脸检测分类器
    faceDetectorLoaded = faceCascade.load("haarcascade_frontalface_alt.xml");
    if (!faceDetectorLoaded) {
        qDebug() << "警告: 无法加载人脸检测分类器";
    }

    // 初始化录制相关
    isRecording = false;
    recordSeconds = 0;
    recordTimer = new QTimer(this);
    connect(recordTimer, &QTimer::timeout, this, &Widget::updateRecordTime);

    // 连接信号槽
    connect(timer, &QTimer::timeout, this, &Widget::readFrame);
    connect(ui->sliderParam, &QSlider::valueChanged, this, &Widget::on_sliderParam_valueChanged);
    connect(ui->comboCamera, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &Widget::on_comboCamera_currentIndexChanged);
    connect(ui->comboResolution, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &Widget::on_comboResolution_currentIndexChanged);

    updateParamDisplay();
}

Widget::~Widget()
{
    // 停止录制
    if (isRecording) {
        isRecording = false;
        videoWriter.release();
        recordTimer->stop();
    }
    // 确保释放摄像头资源
    if (timer->isActive()) {
        timer->stop();
    }
    if (cap.isOpened()) {
        cap.release();
    }
    delete ui;
}

void Widget::readFrame()
{
    cap.read(src_image);
    if (src_image.empty()) return;

    // 应用图像处理
    Mat processed_image = applyImageProcessing(src_image, currentMode);

    // 添加水印
    if (ui->checkWatermark->isChecked()) {
        addWatermark(processed_image);
    }

    currentFrame = processed_image.clone();  // 保存当前帧用于截图

    // 如果正在录制，写入视频帧
    if (isRecording && videoWriter.isOpened()) {
        videoWriter.write(currentFrame);
    }

    QImage img = MatImageToQt(processed_image);
    ui->label->setPixmap(QPixmap::fromImage(img));

    // 计算帧率
    frameCount++;
    qint64 elapsed = fpsTimer.elapsed();
    if (elapsed >= 1000) {  // 每秒更新一次
        currentFps = frameCount * 1000.0 / elapsed;
        ui->labelFps->setText(QString("帧率: %1").arg(currentFps, 0, 'f', 1));
        frameCount = 0;
        fpsTimer.restart();
    }
}

void Widget::on_pushButton_clicked()
{
    // 防止重复打开
    if (cap.isOpened()) {
        return;
    }

    cap.open(cameraIndex);
    if (!cap.isOpened()) {
        QMessageBox::warning(this, "错误", QString("无法打开摄像头 %1").arg(cameraIndex));
        return;
    }

    // 设置分辨率
    cap.set(CAP_PROP_FRAME_WIDTH, frameWidth);
    cap.set(CAP_PROP_FRAME_HEIGHT, frameHeight);

    // 重置帧率计数
    frameCount = 0;
    fpsTimer.start();

    timer->start(FRAME_INTERVAL_MS);
}

void Widget::on_pushButton_2_clicked()
{
    timer->stop();
    cap.release();
    ui->label->clear();
    ui->labelFps->setText("帧率: 0");
}

void Widget::on_comboBox_currentIndexChanged(int index)
{
    currentMode = static_cast<ProcessMode>(index);
    updateParamDisplay();
}

// 滑块值改变
void Widget::on_sliderParam_valueChanged(int value)
{
    // 确保模糊核大小为奇数
    if (currentMode == BLUR || currentMode == MEDIAN_BLUR) {
        if (value % 2 == 0) value++;
    }
    paramValue = value;
    ui->labelParam->setText(QString("参数值: %1").arg(paramValue));
}

// 更新参数显示
void Widget::updateParamDisplay()
{
    QString paramName;
    int minVal = 1, maxVal = 50, defaultVal = 15;

    switch (currentMode) {
    case BLUR:
    case MEDIAN_BLUR:
        paramName = "模糊强度:";
        minVal = 1; maxVal = 51; defaultVal = 15;
        break;
    case CANNY:
        paramName = "边缘阈值:";
        minVal = 10; maxVal = 200; defaultVal = 50;
        break;
    case BINARY:
        paramName = "二值化阈值:";
        minVal = 0; maxVal = 255; defaultVal = 127;
        break;
    case COLOR_ENHANCE:
        paramName = "亮度调节:";
        minVal = -50; maxVal = 50; defaultVal = 20;
        break;
    case SHARPEN:
        paramName = "锐化强度:";
        minVal = 1; maxVal = 10; defaultVal = 5;
        break;
    default:
        paramName = "参数 (不可调):";
        ui->sliderParam->setEnabled(false);
        ui->labelParamName->setText(paramName);
        return;
    }

    ui->sliderParam->setEnabled(true);
    ui->sliderParam->setMinimum(minVal);
    ui->sliderParam->setMaximum(maxVal);
    ui->sliderParam->setValue(defaultVal);
    paramValue = defaultVal;
    ui->labelParamName->setText(paramName);
    ui->labelParam->setText(QString("参数值: %1").arg(paramValue));
}

// 摄像头选择
void Widget::on_comboCamera_currentIndexChanged(int index)
{
    cameraIndex = index;
}

// 分辨率选择
void Widget::on_comboResolution_currentIndexChanged(int index)
{
    switch (index) {
    case 0: frameWidth = 640;  frameHeight = 480;  break;
    case 1: frameWidth = 800;  frameHeight = 600;  break;
    case 2: frameWidth = 1280; frameHeight = 720;  break;
    case 3: frameWidth = 1920; frameHeight = 1080; break;
    default: frameWidth = 640; frameHeight = 480;  break;
    }

    // 如果摄像头已打开，重新设置分辨率
    if (cap.isOpened()) {
        cap.set(CAP_PROP_FRAME_WIDTH, frameWidth);
        cap.set(CAP_PROP_FRAME_HEIGHT, frameHeight);
    }
}

// 添加水印
void Widget::addWatermark(Mat &frame)
{
    QString text = ui->editWatermark->text();
    if (text.isEmpty()) {
        text = "Watermark";
    }

    // 转换为 std::string
    string watermarkText = text.toStdString();

    // 设置水印参数
    int fontFace = FONT_HERSHEY_SIMPLEX;
    double fontScale = 0.8;
    int thickness = 2;
    int baseline = 0;

    // 获取文字大小
    Size textSize = getTextSize(watermarkText, fontFace, fontScale, thickness, &baseline);

    // 水印位置（右下角）
    Point textOrg(frame.cols - textSize.width - 10, frame.rows - 10);

    // 绘制阴影（增加可读性）
    putText(frame, watermarkText, Point(textOrg.x + 2, textOrg.y + 2),
            fontFace, fontScale, Scalar(0, 0, 0), thickness + 1);

    // 绘制白色文字
    putText(frame, watermarkText, textOrg,
            fontFace, fontScale, Scalar(255, 255, 255), thickness);
}

//Mat转成QImage
QImage Widget::MatImageToQt(const Mat &src)
{
    //CV_8UC1 8位无符号的单通道---灰度图片
    if(src.type() == CV_8UC1)
    {
        //使用给定的大小和格式构造图像
        //QImage(int width, int height, Format format)
        QImage qImage(src.cols,src.rows,QImage::Format_Indexed8);
        //扩展颜色表的颜色数目
        qImage.setColorCount(256);

        //在给定的索引设置颜色
        for(int i = 0; i < 256; i ++)
        {
            //得到一个黑白图
            qImage.setColor(i,qRgb(i,i,i));
        }
        //复制输入图像,data数据段的首地址
        uchar *pSrc = src.data;
        //
        for(int row = 0; row < src.rows; row ++)
        {
            //遍历像素指针
            uchar *pDest = qImage.scanLine(row);
            //从源src所指的内存地址的起始位置开始拷贝n个
            //字节到目标dest所指的内存地址的起始位置中
            memcpy(pDest,pSrc,src.cols);
            //图像层像素地址
            pSrc += src.step;
        }
        return qImage;
    }
    //为3通道的彩色图片
    else if(src.type() == CV_8UC3)
    {
        //得到图像的的首地址
        const uchar *pSrc = (const uchar*)src.data;
        //以src构造图片
        QImage qImage(pSrc,src.cols,src.rows,src.step,QImage::Format_RGB888);
        //在不改变实际图像数据的条件下，交换红蓝通道
        return qImage.rgbSwapped();
    }
    //四通道图片，带Alpha通道的RGB彩色图像
    else if(src.type() == CV_8UC4)
    {
        const uchar *pSrc = (const uchar*)src.data;
        QImage qImage(pSrc, src.cols, src.rows, src.step, QImage::Format_ARGB32);
        //返回图像的子区域作为一个新图像
        return qImage.copy();
    }
    else
    {
        return QImage();
    }
}

// 图像处理函数实现
Mat Widget::applyImageProcessing(const Mat &src, ProcessMode mode)
{
    Mat dst;

    switch(mode)
    {
    case NORMAL:
        // 原始图像，不做处理
        return src.clone();

    // ========== 滤镜效果 ==========
    case GRAY:
        // 灰度转换
        cvtColor(src, dst, COLOR_BGR2GRAY);
        cvtColor(dst, dst, COLOR_GRAY2BGR);  // 转回BGR以便显示
        return dst;

    case BLUR:
        // 高斯模糊 - 使用可调参数
        {
            int ksize = paramValue | 1;  // 确保为奇数
            GaussianBlur(src, dst, Size(ksize, ksize), 0);
        }
        return dst;

    case MEDIAN_BLUR:
        // 中值模糊 - 使用可调参数
        {
            int ksize = paramValue | 1;  // 确保为奇数
            medianBlur(src, dst, ksize);
        }
        return dst;

    case CANNY:
        // Canny边缘检测 - 使用可调参数
        {
            Mat gray;
            cvtColor(src, gray, COLOR_BGR2GRAY);
            Canny(gray, dst, paramValue, paramValue * 3);
            cvtColor(dst, dst, COLOR_GRAY2BGR);
        }
        return dst;

    case SOBEL:
        // Sobel边缘检测
        {
            Mat gray, grad_x, grad_y, abs_grad_x, abs_grad_y;
            cvtColor(src, gray, COLOR_BGR2GRAY);
            Sobel(gray, grad_x, CV_16S, 1, 0);
            Sobel(gray, grad_y, CV_16S, 0, 1);
            convertScaleAbs(grad_x, abs_grad_x);
            convertScaleAbs(grad_y, abs_grad_y);
            addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0, dst);
            cvtColor(dst, dst, COLOR_GRAY2BGR);
        }
        return dst;

    case SHARPEN:
        // 锐化 - 使用可调参数
        {
            float strength = paramValue;
            Mat kernel = (Mat_<float>(3,3) << 0, -1, 0,
                                               -1, 4 + strength, -1,
                                               0, -1, 0);
            filter2D(src, dst, src.depth(), kernel);
        }
        return dst;

    case INVERT:
        // 颜色反转
        bitwise_not(src, dst);
        return dst;

    case BINARY:
        // 二值化 - 使用可调参数
        {
            Mat gray;
            cvtColor(src, gray, COLOR_BGR2GRAY);
            threshold(gray, dst, paramValue, 255, THRESH_BINARY);
            cvtColor(dst, dst, COLOR_GRAY2BGR);
        }
        return dst;

    // ========== 颜色空间处理 ==========
    case HSV_ADJUST:
        // HSV调整（增加饱和度）
        {
            Mat hsv;
            cvtColor(src, hsv, COLOR_BGR2HSV);
            vector<Mat> channels;
            split(hsv, channels);
            channels[1] = channels[1] * 1.5;  // 增加饱和度
            merge(channels, hsv);
            cvtColor(hsv, dst, COLOR_HSV2BGR);
        }
        return dst;

    case COLOR_ENHANCE:
        // 色彩增强 - 使用可调参数
        {
            src.convertTo(dst, -1, 1.3, paramValue);  // 对比度1.3，亮度可调
        }
        return dst;

    case RED_EXTRACT:
        // 红色提取
        {
            Mat hsv;
            cvtColor(src, hsv, COLOR_BGR2HSV);
            Mat mask1, mask2, mask;
            inRange(hsv, Scalar(0, 100, 100), Scalar(10, 255, 255), mask1);
            inRange(hsv, Scalar(160, 100, 100), Scalar(180, 255, 255), mask2);
            mask = mask1 | mask2;
            bitwise_and(src, src, dst, mask);
        }
        return dst;

    case GREEN_EXTRACT:
        // 绿色提取 - 优化版(适应不同光照条件)
        {
            Mat hsv, mask;
            cvtColor(src, hsv, COLOR_BGR2HSV);

            // 降低饱和度和亮度的最小阈值,以适应强光照条件
            // H: 40-80 更精准的绿色范围
            // S: 30-255 降低饱和度下限,捕捉浅绿色
            // V: 40-255 降低亮度下限,包含更多光照变化
            inRange(hsv, Scalar(40, 30, 40), Scalar(80, 255, 255), mask);

            // 形态学操作去除噪点
            Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
            morphologyEx(mask, mask, MORPH_OPEN, kernel);   // 开运算去噪
            morphologyEx(mask, mask, MORPH_CLOSE, kernel);  // 闭运算填充

            bitwise_and(src, src, dst, mask);
        }
        return dst;

    case BLUE_EXTRACT:
        // 蓝色提取
        {
            Mat hsv, mask;
            cvtColor(src, hsv, COLOR_BGR2HSV);
            inRange(hsv, Scalar(100, 100, 100), Scalar(130, 255, 255), mask);
            bitwise_and(src, src, dst, mask);
        }
        return dst;

    // ========== 特效与变换 ==========
    case FLIP_HORIZONTAL:
        // 水平镜像
        flip(src, dst, 1);
        return dst;

    case FLIP_VERTICAL:
        // 垂直镜像
        flip(src, dst, 0);
        return dst;

    case PROC_ROTATE_90:
        // 旋转90度（顺时针）
        rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
        return dst;

    case PROC_ROTATE_180:
        // 旋转180度
        rotate(src, dst, cv::ROTATE_180);
        return dst;

    case CARTOONIZE:
        // 卡通化效果
        {
            Mat gray;
            cvtColor(src, gray, COLOR_BGR2GRAY);
            medianBlur(gray, gray, 7);

            // 边缘检测
            Mat edges;
            adaptiveThreshold(gray, edges, 255, ADAPTIVE_THRESH_MEAN_C,
                            THRESH_BINARY, 9, 2);

            // 双边滤波平滑颜色
            Mat color;
            bilateralFilter(src, color, 9, 300, 300);

            // 合并边缘和颜色
            cvtColor(edges, edges, COLOR_GRAY2BGR);
            bitwise_and(color, edges, dst);
        }
        return dst;

    // ========== 人脸相关 ==========
    case FACE_DETECT:
        // 人脸检测
        {
            dst = src.clone();
            vector<Rect> faces = detectFaces(src);
            for (const auto &face : faces) {
                rectangle(dst, face, Scalar(0, 255, 0), 2);
                // 显示人脸数量
                putText(dst, "Face", Point(face.x, face.y - 5),
                       FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
            }
        }
        return dst;

    case FACE_BEAUTY:
        // 人脸美颜
        {
            dst = src.clone();
            vector<Rect> faces = detectFaces(src);
            applyBeauty(dst, faces);
        }
        return dst;

    case FACE_STICKER:
        // 动态贴纸
        {
            dst = src.clone();
            vector<Rect> faces = detectFaces(src);
            applySticker(dst, faces);
        }
        return dst;

    case BACKGROUND_BLUR:
        // 背景虚化（基于人脸检测）
        {
            dst = src.clone();
            vector<Rect> faces = detectFaces(src);

            if (!faces.empty()) {
                // 创建模糊背景
                Mat blurred;
                GaussianBlur(src, blurred, Size(31, 31), 0);

                // 创建人脸区域蒙版
                Mat mask = Mat::zeros(src.size(), CV_8UC1);
                for (const auto &face : faces) {
                    // 扩大人脸区域以包含头部和部分身体
                    Rect expandedFace = face;
                    expandedFace.x = max(0, face.x - face.width / 4);
                    expandedFace.y = max(0, face.y - face.height / 2);
                    expandedFace.width = min(src.cols - expandedFace.x, face.width * 3 / 2);
                    expandedFace.height = min(src.rows - expandedFace.y, face.height * 2);

                    // 绘制椭圆形蒙版
                    ellipse(mask,
                           Point(expandedFace.x + expandedFace.width/2,
                                 expandedFace.y + expandedFace.height/2),
                           Size(expandedFace.width/2, expandedFace.height/2),
                           0, 0, 360, Scalar(255), -1);
                }

                // 对蒙版进行羽化处理
                GaussianBlur(mask, mask, Size(21, 21), 0);

                // 合成：前景（原图）+ 背景（模糊）
                for (int y = 0; y < src.rows; y++) {
                    for (int x = 0; x < src.cols; x++) {
                        float alpha = mask.at<uchar>(y, x) / 255.0f;
                        dst.at<Vec3b>(y, x) = src.at<Vec3b>(y, x) * alpha +
                                               blurred.at<Vec3b>(y, x) * (1 - alpha);
                    }
                }
            } else {
                // 如果没有检测到人脸，轻微模糊整个画面
                GaussianBlur(src, dst, Size(5, 5), 0);
            }
        }
        return dst;

    default:
        return src.clone();
    }
}

// 截图保存功能
void Widget::on_btnCapture_clicked()
{
    if (currentFrame.empty()) {
        QMessageBox::warning(this, "提示", "没有可保存的图像，请先打开摄像头");
        return;
    }

    // 生成默认文件名（带时间戳）
    QString defaultName = QString("capture_%1.png")
        .arg(QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss"));

    QString fileName = QFileDialog::getSaveFileName(this,
        "保存截图",
        defaultName,
        "PNG图片 (*.png);;JPEG图片 (*.jpg);;所有文件 (*)");

    if (fileName.isEmpty()) {
        return;
    }

    // 使用 OpenCV 保存图片
    if (imwrite(fileName.toStdString(), currentFrame)) {
        QMessageBox::information(this, "成功", "截图已保存到:\n" + fileName);
    } else {
        QMessageBox::warning(this, "错误", "保存截图失败");
    }
}

// 人脸检测函数
vector<Rect> Widget::detectFaces(const Mat &frame)
{
    vector<Rect> faces;

    if (!faceDetectorLoaded) {
        return faces;
    }

    Mat gray;
    cvtColor(frame, gray, COLOR_BGR2GRAY);
    equalizeHist(gray, gray);

    // 检测人脸
    faceCascade.detectMultiScale(gray, faces, 1.1, 3, 0,
                                  Size(30, 30), Size(300, 300));

    return faces;
}

// 人脸美颜函数
void Widget::applyBeauty(Mat &frame, const vector<Rect> &faces)
{
    for (const auto &face : faces) {
        // 扩展人脸区域以包含更多皮肤
        Rect expandedFace = face;
        int expandX = face.width * 0.1;
        int expandY = face.height * 0.1;
        expandedFace.x = max(0, face.x - expandX);
        expandedFace.y = max(0, face.y - expandY);
        expandedFace.width = min(frame.cols - expandedFace.x, face.width + 2 * expandX);
        expandedFace.height = min(frame.rows - expandedFace.y, face.height + 2 * expandY);

        // 提取人脸区域
        Mat faceROI = frame(expandedFace);

        // 磨皮效果：双边滤波
        Mat smoothed;
        bilateralFilter(faceROI, smoothed, 9, 75, 75);

        // 美白效果：增加亮度
        Mat brightened;
        smoothed.convertTo(brightened, -1, 1.1, 10);

        // 将处理后的人脸区域复制回原图
        brightened.copyTo(frame(expandedFace));

        // 绘制人脸框（可选）
        rectangle(frame, face, Scalar(255, 182, 193), 1);
    }
}

// 动态贴纸函数
void Widget::applySticker(Mat &frame, const vector<Rect> &faces)
{
    for (const auto &face : faces) {
        // 绘制可爱的猫耳朵
        int earWidth = face.width / 3;
        int earHeight = face.height / 3;

        // 左耳
        Point leftEarCenter(face.x + face.width / 4, face.y - earHeight / 2);
        vector<Point> leftEar;
        leftEar.push_back(Point(leftEarCenter.x - earWidth/2, leftEarCenter.y + earHeight));
        leftEar.push_back(Point(leftEarCenter.x, leftEarCenter.y - earHeight/2));
        leftEar.push_back(Point(leftEarCenter.x + earWidth/2, leftEarCenter.y + earHeight));
        fillConvexPoly(frame, leftEar, Scalar(255, 182, 193));  // 粉色

        // 右耳
        Point rightEarCenter(face.x + face.width * 3 / 4, face.y - earHeight / 2);
        vector<Point> rightEar;
        rightEar.push_back(Point(rightEarCenter.x - earWidth/2, rightEarCenter.y + earHeight));
        rightEar.push_back(Point(rightEarCenter.x, rightEarCenter.y - earHeight/2));
        rightEar.push_back(Point(rightEarCenter.x + earWidth/2, rightEarCenter.y + earHeight));
        fillConvexPoly(frame, rightEar, Scalar(255, 182, 193));  // 粉色

        // 内耳（深色）
        vector<Point> leftInnerEar;
        int innerOffset = earWidth / 6;
        leftInnerEar.push_back(Point(leftEarCenter.x - earWidth/4, leftEarCenter.y + earHeight - innerOffset));
        leftInnerEar.push_back(Point(leftEarCenter.x, leftEarCenter.y));
        leftInnerEar.push_back(Point(leftEarCenter.x + earWidth/4, leftEarCenter.y + earHeight - innerOffset));
        fillConvexPoly(frame, leftInnerEar, Scalar(255, 105, 180));  // 深粉色

        vector<Point> rightInnerEar;
        rightInnerEar.push_back(Point(rightEarCenter.x - earWidth/4, rightEarCenter.y + earHeight - innerOffset));
        rightInnerEar.push_back(Point(rightEarCenter.x, rightEarCenter.y));
        rightInnerEar.push_back(Point(rightEarCenter.x + earWidth/4, rightEarCenter.y + earHeight - innerOffset));
        fillConvexPoly(frame, rightInnerEar, Scalar(255, 105, 180));  // 深粉色

        // 鼻子（小粉色圆形）
        Point noseCenter(face.x + face.width / 2, face.y + face.height * 2 / 3);
        circle(frame, noseCenter, face.width / 15, Scalar(255, 105, 180), -1);

        // 胡须
        int whiskerLength = face.width / 3;
        int whiskerY = face.y + face.height * 3 / 4;
        // 左胡须
        line(frame, Point(face.x + face.width/3, whiskerY),
             Point(face.x - whiskerLength/2, whiskerY - 10), Scalar(0, 0, 0), 2);
        line(frame, Point(face.x + face.width/3, whiskerY + 15),
             Point(face.x - whiskerLength/2, whiskerY + 15), Scalar(0, 0, 0), 2);
        // 右胡须
        line(frame, Point(face.x + face.width*2/3, whiskerY),
             Point(face.x + face.width + whiskerLength/2, whiskerY - 10), Scalar(0, 0, 0), 2);
        line(frame, Point(face.x + face.width*2/3, whiskerY + 15),
             Point(face.x + face.width + whiskerLength/2, whiskerY + 15), Scalar(0, 0, 0), 2);
    }
}

// 录制按钮点击
void Widget::on_btnRecord_clicked()
{
    if (!cap.isOpened()) {
        QMessageBox::warning(this, "提示", "请先打开摄像头");
        return;
    }

    if (!isRecording) {
        // 开始录制
        QString defaultName = QString("video_%1.avi")
            .arg(QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss"));

        QString fileName = QFileDialog::getSaveFileName(this,
            "保存视频",
            defaultName,
            "AVI视频 (*.avi);;MP4视频 (*.mp4);;所有文件 (*)");

        if (fileName.isEmpty()) {
            return;
        }

        // 设置视频编码器
        int fourcc = VideoWriter::fourcc('M', 'J', 'P', 'G');
        double fps = 30.0;

        videoWriter.open(fileName.toStdString(), fourcc, fps,
                        Size(frameWidth, frameHeight));

        if (!videoWriter.isOpened()) {
            QMessageBox::warning(this, "错误", "无法创建视频文件");
            return;
        }

        isRecording = true;
        recordSeconds = 0;
        ui->btnRecord->setText("停止录制");
        ui->labelRecordTime->setText("录制: 00:00");
        recordTimer->start(1000);  // 每秒更新一次
    } else {
        // 停止录制
        isRecording = false;
        videoWriter.release();
        recordTimer->stop();
        ui->btnRecord->setText("开始录制");
        QMessageBox::information(this, "完成", "视频录制已保存");
    }
}

// 更新录制时间
void Widget::updateRecordTime()
{
    recordSeconds++;
    int minutes = recordSeconds / 60;
    int seconds = recordSeconds % 60;
    ui->labelRecordTime->setText(QString("录制: %1:%2")
        .arg(minutes, 2, 10, QChar('0'))
        .arg(seconds, 2, 10, QChar('0')));
}
