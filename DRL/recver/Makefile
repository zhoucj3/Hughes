.PHONY: compile_base peer_server peer_client

VIDEO_NAME := BigBuckBunny

# gn gen out/Base --args='target_os="linux" target_cpu="x64" rtc_build_examples=true' --expose-compile-commands
compile_base:
	cd ./src && \
	autoninja all -C out/Base

output_rgb:
	cd ./yec/Desktop/ && \
	ffmpeg -i source.mp4 \
		-vf "scale=1920:1080,format=rgb24" \
		-f rawvideo \
		./output.rgb

virtual_video:
	sudo modprobe v4l2loopback && \
	ffmpeg -re -loop 1 \
	-i ./yec/Desktop/frame_001.png \
	-vf scale=1920:1080 -r 30 -f v4l2 -pix_fmt yuyv422 \
	/dev/video0

run_recver:
	bash ./script/ctl_recver.sh start

stop_recver:
	bash ./script/ctl_recver.sh stop

peer_client:
	cd ./src/out/Base && \
	./peerconnection_client --server=192.168.44.130 --port=8888