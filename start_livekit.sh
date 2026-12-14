# cd /home/ws/astrabot_data_collection-cn_data_collection_0303
cd astrabot_data_collection-cn_data_collection_0303
# 信令端口 7880 -> 7882（原 7880 被本机其他进程占用）。
#
# --port 只改 HTTP/WebSocket 信令口，其余一律保持 stock 行为：RTC TCP 仍是
# 7881，UDP 媒体段仍是 --dev 模式默认的 7882 起（= rtc.tcp_port + 1，实测
# 与信令口取值无关；`livekit-server ports` 子命令报的 50000-60000 只是静态
# 默认值，与实际运行值不一致）。确需改动它们时再传
# --rtc.tcp_port / --rtc.port_range_start / --rtc.port_range_end。
#
# 改这个端口的话，graph 里 robot_daemon 的 LIVEKIT_SERVER_PORT 要一起改，
# 头显端填的服务器地址也要跟着改。
# source ./.venv/bin/activate
livekit-server --dev --bind 0.0.0.0 --port 7882
