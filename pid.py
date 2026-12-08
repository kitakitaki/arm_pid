"""Single revolute joint: PD/PID with optional gravity compensation.

Standard library only. Run: python joint_pid_demo.py
CSV logs are written beside this file. Angles are radians internally.

结构（依赖方向单向，plant 与 controller 互不认识）:
    QuinticTrajectory  轨迹生成    t -> (q_ref, dq_ref)
    ArmPlant           物理环境    力矩 -> 状态，只包含物理定律
    Encoder            传感器      真实状态 -> 测量值（默认理想）
    JointPID           控制器      测量值 -> 力矩指令
    run_simulation     仿真循环    编排、记录、指标
"""
import csv
import math
import random
from pathlib import Path

# 截断、限幅
def clip(value, lower, upper):
    return max(lower, min(upper, value))
class ArmModel:
    """单连杆机械臂模型"""
    def __init__(self, m:float, l:float,
                 mp:float = 0.0):
        """
        Args:
            m: 机械臂质量，单位 kg。
            l: 机械臂长度，单位 m。
            mp: 末端负载质量，单位 kg。
        """
        self.m = m
        self.l = l
        self.mp = mp
        self.J = (1/3) * m * l**2  # 转动惯量，单位 kg*m^2
        self.J += mp * l**2  # 考虑末端负载的转动惯量
class QuinticTrajectory:
    """轨迹规划"""
    def __init__(self,q0:float,qf:float,t0:float,t:float):
        """
        Args:
            q0: 轨迹起始位置（关节角或位姿），单位与 qf 一致。
            qf: 轨迹目标位置，需与 q0 同一量纲。
            t0: 轨迹起始时间，单位秒 (s)。
            t:持续时间，单位秒。
        """
        self.q0 = q0
        self.qf = qf
        self.t0 = t0
        self.t = t
    def evaluate(self, t:float):
        """计算轨迹在时间 t 的位置、速度、加速度"""
        if t < self.t0:
            return self.q0, 0.0, 0.0
        elif t > self.t0 + self.t:
            return self.qf, 0.0, 0.0
        else:
            tau = (t - self.t0) / self.t
            q = (self.q0 + (self.qf - self.q0) * (10*tau**3 - 15*tau**4 + 6*tau**5))
            dq = ((self.qf - self.q0) * (30*tau**2 - 60*tau**3 + 30*tau**4)) / self.t
            ddq = ((self.qf - self.q0) * (60*tau - 180*tau**2 + 120*tau**3)) / (self.t**2)
            return q, dq, ddq

class ArmPlant:
    """
    物理世界仿真，单连杆机械臂
    约定关节角度q = 0时，连杆竖直向下，逆时针为正
    """
    def __init__(self, arm:ArmModel, damping:float, dt:float,g:float=9.81):
        """
        Args:
            arm: ArmModel 实例，包含机械臂参数。
            damping: 阻尼系数，单位 N*m*s/rad。
            dt: 仿真步长，单位秒 (s)。
            g: 重力加速度，单位 m/s^2。
        """
        self.arm = arm
        self.damping = damping
        self.dt = dt
        self.g = g
    def calculate(self, torque:float, q:float, dq:float):
        """计算下一时刻的状态"""
        """"
        Args:
            torque: 关节力矩，单位 N*m。
            q: 当前关节角度，单位 rad。
            dq: 当前关节角速度，单位 rad/s。
        Returns:
            q_next: 下一时刻关节角度，单位 rad。
            dq_next: 下一时刻关节角速度，单位 rad/s。"""
        # 计算重力矩
        gravity_torque = (self.arm.m + 2*self.arm.mp) * self.g * (self.arm.l / 2) * math.sin(q)
        # 计算阻尼矩，黏性摩擦，未考虑静摩擦
        damping_torque = self.damping * dq
        # 总力矩
        total_torque = torque - gravity_torque - damping_torque
        # 角加速度
        ddq = total_torque / self.arm.J
        # 更新状态
        dq_next = dq + ddq * self.dt
        q_next = q + dq_next * self.dt
        return q_next, dq_next

class Encoder:
    """关节角度传感器"""
    def __init__(self, q_noise_std:float=0.0, v_noise_std:float=0.0):
        """
        Args:
            q_noise_std: 测量噪声标准差，单位 rad。
            v_noise_std: 测量噪声标准差，单位 rad/s。
        """
        self.qnoise_std = q_noise_std
        self.vnoise_std = v_noise_std
    def measure(self, q:float, dq:float):
        """测量关节角度和角速度"""
        q_noise = random.gauss(0, self.qnoise_std)
        v_noise = random.gauss(0, self.vnoise_std)
        return q + q_noise, dq + v_noise

class PID_Controller:
    """PID 控制器"""
    def __init__(self, kp:float, ki:float, kd:float, dt:float, torque_limit:float=None, integral_limit:float=None):
        """
        Args:
            kp: 比例增益。
            ki: 积分增益。
            kd: 微分增益。
            dt: 控制周期，单位秒 (s)。
            torque_limit: 力矩限幅，单位 N*m。若为 None，则不限制。
            integral_limit: 积分限幅，单位 N*m。若为 None，则不限制。
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.torque_limit = torque_limit
        self.integral_limit = integral_limit
        self.integral_error = 0.0
        self.dq_prev_error = 0.0 # 用于速度一阶低通滤波
    def compute(self, q_ref:float, dq_ref:float, q_meas:float, dq_meas:float, tf:float|None=None):
        """计算控制力矩"""
        """
        Args:
            q_ref: 参考关节角度，单位 rad。
            dq_ref: 参考关节角速度，单位 rad/s。
            q_meas: 测量关节角度，单位 rad。
            dq_meas: 测量关节角速度，单位 rad/s。
            tf: 速度一阶低通滤波时间常数，单位秒 (s)。若为 None，则不进行滤波。
        Returns:
            torque: 控制力矩，单位 N*m。"""
        # 速度一阶低通滤波
        if tf is not None:
            alpha = self.dt / (tf + self.dt)
            dq_meas = alpha * dq_meas + (1 - alpha) * self.dq_prev_error
            self.dq_prev_error = dq_meas
        error = q_ref - q_meas
        derror = dq_ref - dq_meas
        # 积分误差累积
        self.integral_error += error * self.dt
        # 限幅处理
        if self.integral_limit is not None:
            self.integral_error = clip(self.integral_error, -self.integral_limit, self.integral_limit)
        # PID 控制律算力矩
        torque = (self.kp * error +
                  self.ki * self.integral_error +
                  self.kd * derror)
        # 限幅处理
        if self.torque_limit is not None:
            torque = clip(torque, -self.torque_limit, self.torque_limit)
        return torque

def run_simulation(arm:ArmModel, plant:ArmPlant, encoder:Encoder, controller:PID_Controller,
                   trajectory:QuinticTrajectory, total_time:float, dt:float, log_file:str):
    """运行仿真循环"""
    # 初始化状态
    q = 0.0  # 初始关节角度
    dq = 0.0  # 初始关节角速度
    time = 0.0
    # 打开日志文件
    with open(log_file, mode='w', newline='') as csvfile:
        fieldnames = ['time', 'q_ref', 'dq_ref', 'q_meas', 'dq_meas', 'torque']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        # 仿真循环
        while time <= total_time:
            # 获取参考轨迹
            q_ref, dq_ref, _ = trajectory.evaluate(time)
            # 测量关节状态
            q_meas, dq_meas = encoder.measure(q, dq)
            # 计算控制力矩
            torque = controller.compute(q_ref, dq_ref, q_meas, dq_meas)
            # 更新物理状态
            q, dq = plant.calculate(torque, q, dq)
            # 写入日志
            writer.writerow({'time': time,
                             'q_ref': q_ref,
                             'dq_ref': dq_ref,
                             'q_meas': q_meas,
                             'dq_meas': dq_meas,
                             'torque': torque})
            # 更新时间
            time += dt
if __name__ == "__main__":
    import sys
    if "--gui" in sys.argv:
        from pid_tuner import main
        main()
        raise SystemExit(0)
    run_simulation(
        arm=ArmModel(m=1.0, l=1.0, mp=0.5),
        plant=ArmPlant(arm=ArmModel(m=1.0, l=1.0, mp=0.5), damping=0.1, dt=0.01),
        encoder=Encoder(q_noise_std=0.01, v_noise_std=0.01),
        controller=PID_Controller(kp=10.0, ki=1.0, kd=2.0, dt=0.01, torque_limit=10.0, integral_limit=1.0),
        trajectory=QuinticTrajectory(q0=0.0, qf=math.pi/2, t0=0.0, t=2.0),
        total_time=5.0,
        dt=0.01,
        log_file="simulation_log.csv"
    )
