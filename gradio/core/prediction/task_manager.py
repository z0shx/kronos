"""
Kronos Gradio - 预测任务管理器
支持异步任务执行、进度监控和任务中断
"""
import asyncio
import threading
import time
from typing import Dict, Any, Optional, Callable, List
from datetime import datetime
import uuid

class PredictionTask:
    """预测任务类"""
    
    def __init__(self, task_id: str, params: Dict[str, Any]):
        self.task_id = task_id
        self.params = params
        self.status = "pending"  # pending, running, completed, failed, cancelled
        self.progress = 0
        self.message = ""
        self.result = None
        self.error = None
        self.created_at = datetime.now()
        self.started_at = None
        self.completed_at = None
        self.cancel_event = asyncio.Event()
    
    def update_progress(self, progress: float, message: str = ""):
        """更新任务进度"""
        self.progress = progress
        self.message = message
        if progress >= 100:
            self.status = "completed"
            self.completed_at = datetime.now()
    
    def set_error(self, error: str):
        """设置错误信息"""
        self.error = error
        self.status = "failed"
        self.completed_at = datetime.now()
    
    def cancel(self):
        """取消任务"""
        self.status = "cancelled"
        self.completed_at = datetime.now()
        self.cancel_event.set()
    
    def is_cancelled(self) -> bool:
        """检查任务是否被取消"""
        return self.cancel_event.is_set()

class PredictionTaskManager:
    """预测任务管理器"""
    
    def __init__(self):
        self.tasks: Dict[str, PredictionTask] = {}
        self.current_task_id: Optional[str] = None
        self._lock = threading.Lock()
    
    def create_task(self, params: Dict[str, Any]) -> str:
        """创建新的预测任务"""
        task_id = str(uuid.uuid4())
        task = PredictionTask(task_id, params)
        
        with self._lock:
            self.tasks[task_id] = task
        
        return task_id
    
    def get_task(self, task_id: str) -> Optional[PredictionTask]:
        """获取任务信息"""
        with self._lock:
            return self.tasks.get(task_id)
    
    def get_current_task(self) -> Optional[PredictionTask]:
        """获取当前运行的任务"""
        if self.current_task_id:
            return self.get_task(self.current_task_id)
        return None
    
    def get_status(self) -> str:
        """获取任务管理器状态"""
        with self._lock:
            if self.current_task_id:
                current_task = self.get_task(self.current_task_id)
                if current_task:
                    return f"运行中 - 任务ID: {current_task.task_id}"
            return "空闲"
    
    def start_task(self, task_id: str):
        """开始执行任务"""
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].status = "running"
                self.tasks[task_id].started_at = datetime.now()
                self.current_task_id = task_id
    
    def complete_task(self, task_id: str, result: Any = None):
        """完成任务"""
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].result = result
                self.tasks[task_id].status = "completed"
                self.tasks[task_id].completed_at = datetime.now()
                if self.current_task_id == task_id:
                    self.current_task_id = None
    
    def fail_task(self, task_id: str, error: str):
        """任务失败"""
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].set_error(error)
                if self.current_task_id == task_id:
                    self.current_task_id = None
    
    def cancel_task(self, task_id: str):
        """取消任务"""
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].cancel()
                if self.current_task_id == task_id:
                    self.current_task_id = None
    
    def cancel_current_task(self):
        """取消当前任务"""
        if self.current_task_id:
            self.cancel_task(self.current_task_id)
    
    def update_task_progress(self, task_id: str, progress: float, message: str = ""):
        """更新任务进度"""
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].update_progress(progress, message)
    
    def cleanup_old_tasks(self, max_tasks: int = 50):
        """清理旧任务"""
        with self._lock:
            if len(self.tasks) > max_tasks:
                # 按创建时间排序，保留最新的任务
                sorted_tasks = sorted(
                    self.tasks.items(),
                    key=lambda x: x[1].created_at,
                    reverse=True
                )
                
                # 保留最新的任务
                keep_tasks = dict(sorted_tasks[:max_tasks])
                self.tasks = keep_tasks
    
    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """获取任务状态信息"""
        task = self.get_task(task_id)
        if not task:
            return {"error": "任务不存在"}
        
        return {
            "task_id": task.task_id,
            "status": task.status,
            "progress": task.progress,
            "message": task.message,
            "created_at": task.created_at.isoformat(),
            "started_at": task.started_at.isoformat() if task.started_at else None,
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "error": task.error,
            "params": task.params
        }
    
    def get_all_tasks_status(self) -> List[Dict[str, Any]]:
        """获取所有任务状态"""
        with self._lock:
            return [self.get_task_status(task_id) for task_id in self.tasks.keys()]

# 全局任务管理器实例
task_manager = PredictionTaskManager()

def get_task_manager() -> PredictionTaskManager:
    """获取全局任务管理器"""
    return task_manager

async def run_prediction_with_task_manager(
    model_name: str,
    data_file: str,
    timeframe: str,
    lookback_window: int,
    predict_window: int,
    update_data: bool,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """
    使用任务管理器运行预测任务
    """
    from .predictor import predict_with_kronos_model
    
    # 创建任务参数
    task_params = {
        "model_name": model_name,
        "data_file": data_file,
        "timeframe": timeframe,
        "lookback_window": lookback_window,
        "predict_window": predict_window,
        "update_data": update_data
    }
    
    # 创建任务
    task_id = task_manager.create_task(task_params)
    task_manager.start_task(task_id)
    
    # 创建进度回调包装器
    def wrapped_progress_callback(message: str):
        # 提取进度百分比
        progress = 0
        if '[' in message and '%]' in message:
            try:
                progress_str = message.split('[')[1].split('%]')[0]
                progress = float(progress_str)
            except:
                pass
        
        # 更新任务进度
        task_manager.update_task_progress(task_id, progress, message)
        
        # 调用原始回调
        if progress_callback:
            progress_callback(message)
    
    try:
        # 检查任务是否被取消
        task = task_manager.get_task(task_id)
        if task and task.is_cancelled():
            raise asyncio.CancelledError("任务已被取消")
        
        # 执行预测
        result = await predict_with_kronos_model(
            model_name=model_name,
            data_file=data_file,
            timeframe=timeframe,
            lookback_window=lookback_window,
            predict_window=predict_window,
            update_data=update_data,
            progress_callback=wrapped_progress_callback
        )
        
        # 完成任务
        task_manager.complete_task(task_id, result)
        
        return {
            "task_id": task_id,
            "status": "completed",
            "result": result
        }
        
    except asyncio.CancelledError:
        task_manager.cancel_task(task_id)
        return {
            "task_id": task_id,
            "status": "cancelled",
            "error": "任务已被取消"
        }
    except Exception as e:
        error_msg = str(e)
        task_manager.fail_task(task_id, error_msg)
        return {
            "task_id": task_id,
            "status": "failed",
            "error": error_msg
        }