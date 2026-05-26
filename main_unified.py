import sys
import traceback
from PyQt5 import QtCore, QtGui, QtWidgets

# 导入两个系统
try:
    from insole_system import DualMainWindow as InsoleMainWindow
except ImportError as e:
    print(f"导入鞋垫系统失败，请检查是否已有 insole_system.py: {e}")
    sys.exit(1)

try:
    from emg_system import MultiMainWindow as EmgMainWindow
except ImportError as e:
    print(f"导入EMG系统失败，请检查是否已有 emg_system.py: {e}")
    sys.exit(1)


class MasterDashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("生物力学与生理信号综合工作站 (Insole + EMG/IMU + Video) v2.0 - 全局同步版")
        self.resize(1800, 1000)
        
        # 全局暗色主题
        self.setStyleSheet("""
        QMainWindow { background-color: #1e1e1e; }
        QTabWidget::pane { border: 1px solid #3e3e3e; background: #252526; }
        QTabBar::tab { background: #2d2d2d; color: #aaaaaa; padding: 10px 20px; font-size: 14px; font-weight: bold;}
        QTabBar::tab:selected { background: #1e1e1e; color: #00AACC; border-bottom: 3px solid #00AACC; }
        QToolBar { background: #333333; border-bottom: 2px solid #555555; spacing: 10px; padding: 5px;}
        """)

        # 1. 顶部全局控制栏
        toolbar = QtWidgets.QToolBar("Global Controls")
        toolbar.setMovable(False)
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar)
        
        self.btn_global_rec = QtWidgets.QPushButton("🔴 一键全局同步录制 (Global Sync Record)")
        self.btn_global_rec.setCheckable(True)
        self.btn_global_rec.setMinimumHeight(40)
        self.btn_global_rec.setStyleSheet("background-color: #AA0000; color: white; font-size: 16px; font-weight: bold; border-radius: 4px; padding: 8px 15px;")
        self.btn_global_rec.clicked.connect(self.toggle_global_recording)
        
        lbl_hint = QtWidgets.QLabel("   💡 提示: 请先在下方 EMG 标签页的表格中勾选设备并设置文件名。点击此按钮将同时触发 鞋垫 + EMG + 摄像头 的时间戳对齐录制。")
        lbl_hint.setStyleSheet("color: #CCCCCC; font-size: 14px;")
        
        toolbar.addWidget(self.btn_global_rec)
        toolbar.addWidget(lbl_hint)

        # 2. 标签页主体
        self.main_tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.main_tabs)

        # 实例化子系统
        print("正在初始化智能鞋垫系统...")
        self.insole_app = InsoleMainWindow()
        print("正在初始化 EMG/IMU 多通道系统...")
        self.emg_app = EmgMainWindow()

        # 3. 隐藏子系统原本的独立录制按钮，避免误触导致时间戳不同步
        try:
            self.insole_app.btn_rec.setVisible(False)
            self.emg_app.overview.btn_rec_on.setVisible(False)
            self.emg_app.overview.btn_rec_off.setVisible(False)
        except Exception as e:
            print(f"隐藏子系统独立录制按钮时出现小错误，不影响运行: {e}")

        # 将子系统的界面嵌入顶级 Tab
        self.main_tabs.addTab(self.insole_app.centralWidget(), "👣 智能压力鞋垫系统 (Dual Insole)")
        self.main_tabs.addTab(self.emg_app.centralWidget(), "⚡ EMG / IMU / 视频 多通道系统 (Max 17 Devices)")

    def toggle_global_recording(self, checked):
        if checked:
            # --- 开启全局录制 ---
            # 1. 检查 EMG 系统是否有勾选设备
            selected_emg = self.emg_app.overview._selected_device_indices()
            if not selected_emg:
                QtWidgets.QMessageBox.warning(self, "警告", "EMG 系统中没有勾选要录制的设备！\n\n请先在 EMG 标签页的 'Overview / Battery / Record' 页面，勾选左侧表格中的 'Record' 复选框。")
                self.btn_global_rec.setChecked(False) # 弹起按钮
                return

            # UI 状态变更
            self.btn_global_rec.setText("⬛ 停止全局录制 (Stop Global Record)")
            self.btn_global_rec.setStyleSheet("background-color: #00AA00; color: white; font-size: 16px; font-weight: bold; border-radius: 4px; padding: 8px 15px;")
            
            # 2. 触发鞋垫录制
            if not self.insole_app.l_panel.is_recording:
                self.insole_app.toggle_rec() 
            
            # 3. 触发 EMG & 摄像头录制
            self.emg_app.overview._record_start()
            
            print("▶️ 全局同步录制已启动！鞋垫、EMG、摄像头的 Unix 时间戳现已对齐。")
            
        else:
            # --- 停止全局录制 ---
            # UI 状态变更
            self.btn_global_rec.setText("🔴 一键全局同步录制 (Global Sync Record)")
            self.btn_global_rec.setStyleSheet("background-color: #AA0000; color: white; font-size: 16px; font-weight: bold; border-radius: 4px; padding: 8px 15px;")
            
            # 1. 停止鞋垫录制
            if self.insole_app.l_panel.is_recording:
                self.insole_app.toggle_rec()
                
            # 2. 停止 EMG & 摄像头录制
            self.emg_app.overview._record_stop()
            
            print("⏹️ 全局同步录制已停止，所有文件已安全保存。")

    def closeEvent(self, event: QtGui.QCloseEvent):
        """
        捕获窗口关闭事件，确保所有录制安全停止，端口和线程正常释放
        """
        reply = QtWidgets.QMessageBox.question(
            self, '确认退出',
            "确定要退出综合工作站吗？\n如果正在录制，将自动保存所有数据。",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No
        )

        if reply == QtWidgets.QMessageBox.Yes:
            print("正在安全关闭系统...")
            # 退出前确保停止录制，保存文件
            if self.btn_global_rec.isChecked():
                self.toggle_global_recording(False) 
                
            try: 
                self.insole_app.closeEvent(event)
            except Exception as e: 
                print(f"鞋垫系统清理异常: {e}")
                
            try: 
                self.emg_app.closeEvent(event)
            except Exception as e: 
                print(f"EMG系统清理异常: {e}")
                
            event.accept()
        else:
            event.ignore()

def main():
    # 整个进程只需唯一一个 QApplication
    app = QtWidgets.QApplication(sys.argv)
    
    # 全局异常捕获，防止 GUI 发生未知错误时直接无提示闪退
    sys.excepthook = lambda exctype, value, tb: print("全局异常:", "".join(traceback.format_exception(exctype, value, tb)))

    dashboard = MasterDashboard()
    dashboard.show()
    
    # 进入主事件循环
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
