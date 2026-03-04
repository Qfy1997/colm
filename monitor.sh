#!/bin/bash

# 设置运行时间（例如 1 小时）
end=$((SECONDS+36000))
while [ $SECONDS -lt $end ]; do
   # 获取内存使用率
   MEMORY=$(free -m | awk 'NR==2{printf "%.2f%%\t\t", $3*100/$2 }')
   # 获取磁盘使用率
   DISK=$(df -h | awk '$NF=="/"{printf "%s\t\t", $5}')
   # 获取 CPU 负载
   CPU=$(top -bn1 | grep load | awk '{printf "%.2f%%\t\t\n", $(NF-2)}')
   # 获取当前进程情况
   Process=$(ps -p 299170 -o pid,ppid,user,%cpu,%mem,stat,time,cmd)
   #监听上一命令的状态是否发生变化
   backtrace1=$?
   # 输出监控数据
   printf "Memory\t\tDisk\t\tCPU\n"
   echo "$MEMORY$DISK$CPU"
   echo "=============="
   echo "$Process"
   echo "++++++++++++++"
   echo "$backtrace1"
   if [ $backtrace1 -eq 1 ]; then
   python main1.py
   break
   fi
   # 每 10 秒刷新一次
   sleep 10
done