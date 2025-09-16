.PHONY: compile_base peer_server peer_client

VIDEO_NAME := BigBuckBunny
VIDEO_NAMES := BigBuckBunny CSGO RoastDuck

OUTPUT_TARGETS := $(patsubst %,output_%_rgb,$(VIDEO_NAMES))

output_rgbs: $(OUTPUT_TARGETS)

output_%_rgb: ./yec/Desktop/RFABR/video_feature/video/%/source.mp4
	@echo "Processing video: $*"
	ffmpeg -i $< \
	   -vf "scale=1920:1080,format=bgr24" \
	   -f rawvideo \
	   /home/zcj/package/WebRTC/yec/Desktop/VideoRGB/$*.rgb

# gn gen out/Base --args='target_os="linux" target_cpu="x64" rtc_build_examples=true' --expose-compile-commands
compile_base:
	cd ./src && \
	autoninja all -C out/Base

output_rgb:
	cd ./yec/Desktop/RFABR/video_feature/video/$(VIDEO_NAME) && \
	ffmpeg -i source.mp4 \
		-vf "scale=1920:1080,format=bgr24" \
		-f rawvideo \
		/home/zcj/package/WebRTC/yec/Desktop/VideoRGB/$(VIDEO_NAME).rgb

virtual_video:
	sudo modprobe v4l2loopback && \
	ffmpeg -re -loop 1 \
	-i ./yec/Desktop/RFABR/out_frame/BigBuckBunny/180P/frame_001.png \
	-vf scale=1920:1080 -r 30 -f v4l2 -pix_fmt yuyv422 \
	/dev/video0

local_peer_client:
	cd ./src/out/Base && \
	./peerconnection_client --server=127.0.0.1 --port=8888

run_sender:
	bash ./script/ctl_sender.sh start
	tmux attach -t rtc_sender

stop_sender:
	bash ./script/ctl_sender.sh stop

disable_eth0:
	sudo iptables -A OUTPUT -o eth0 -d 192.168.44.0/24 -j DROP