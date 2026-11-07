# 后台执行 train.sh，并输出日志到 out.log
nohup python ./train.py >out.log 2>&1 &

# 跟踪 out.log 日志文件
tail -n 100 -f ./out.log 

# 杀死后台 train.py 进程
# ps -aux | grep train.py | grep -v grep | awk '{print $2}' | xargs kill

# 如果遇到 gpu 内存未正确释放，可执行以下命令强制杀死占用 gpu 的僵尸进程
# 如果是非root用户，一般只能杀死当前用户的进程
# fuser -v /dev/nvidia* |awk '{for(i=1;i<=NF;i++)print "kill -9 " $i;}' | sh
