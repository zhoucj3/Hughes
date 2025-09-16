#!/bin/bash

# Define session name
SESSION_NAME="rtc_sender"

# Define pane names (used for targeting and information)
PANE_NAMES=("vv" "tc" "ms" "ps" "pc")

# Define pane information: "pane_name:directory:start_command"
PANE_INFO=(
    "vv:/home/zcj/package/WebRTC/:make virtual_video"                                 # virtual video
    "tc:/home/zcj/package/WebRTC/yec/Desktop/RFABR/:sudo -E python3 ./emulated-dataset/tc_hughes.py" # traffic control
    "ms:/home/zcj/package/WebRTC/yec/Desktop/RFABR/:python3 ./main.py"            # main.py
    "ps:/home/zcj/package/WebRTC/src/out/Base/:./peerconnection_server --port=8888"     # peer server
    "pc:/home/zcj/package/WebRTC/src/out/Base/:./peerconnection_client --server=192.168.44.130 --port=8888 --autoconnect=true" # peer client
)

# --- Helper Functions ---
get_pane_name() {
    echo "$1" | cut -d':' -f1
}

get_pane_dir() {
    echo "$1" | cut -d':' -f2
}

get_pane_command() {
    echo "$1" | cut -d':' -f3
}

# --- Start Session Function ---
start_session() {
    echo "🚀 Starting the '$SESSION_NAME' tmux session..."

    # 1. Check if tmux is installed
    echo "🔎 Checking for tmux installation..."
    if ! command -v tmux &> /dev/null; then
        echo "❌ Error: tmux is not installed. Please install tmux first."
        exit 1
    fi
    echo "👍 tmux is installed."

    # 2. Check if the session already exists
    echo "🔎 Checking for existing '$SESSION_NAME' session..."
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "⚠️ Warning: A tmux session named '$SESSION_NAME' already exists."
        echo "   You can attach to it using: tmux attach-session -t $SESSION_NAME"
        echo "   Or kill it using: tmux kill-session -t $SESSION_NAME"
        exit 0
    fi
    echo "👍 No existing '$SESSION_NAME' session found. Proceeding with creation."

    # 3. Create the new detached tmux session and the first pane
    first_pane_info="${PANE_INFO[0]}"
    first_pane_name=$(get_pane_name "$first_pane_info")
    first_pane_dir=$(get_pane_dir "$first_pane_info")

    echo "✨ Creating new tmux session '$SESSION_NAME' with first pane '$first_pane_name' in directory '$first_pane_dir'..."
    tmux new-session -d -s "$SESSION_NAME" -n "main_window" -c "$first_pane_dir"
    tmux select-pane -T "$first_pane_name" # Rename the first pane
    echo "✅ Session and first pane created."

    # 4. Create and configure subsequent panes
    for i in $(seq 1 $((${#PANE_INFO[@]} - 1))); do
        pane_info="${PANE_INFO[$i]}"
        pane_name=$(get_pane_name "$pane_info")
        pane_dir=$(get_pane_dir "$pane_info")
        pane_index_for_split=$(($i - 1)) # Splitting relative to the previous pane

        echo "🛠️ Creating pane '$pane_name' (index $i) in directory '$pane_dir'..."
        tmux split-window -v -t "${SESSION_NAME}:main_window.$pane_index_for_split" -c "$pane_dir"
        tmux select-pane -t "${SESSION_NAME}:main_window.$i" -T "$pane_name"
        tmux select-layout -t "${SESSION_NAME}:main_window" tiled # Apply tiled layout to the window after each split
        echo "✅ Pane '$pane_name' created."
    done
    tmux select-layout -t "${SESSION_NAME}:main_window" tiled # Ensure layout is correctly applied

    echo "⏳ Waiting a moment for panes to initialize..."
    sleep 1

    # 5. Send initial commands to each pane
    echo "🚀 Sending startup commands to panes..."
    for i in "${!PANE_INFO[@]}"; do
        pane_info="${PANE_INFO[$i]}"
        pane_name=$(get_pane_name "$pane_info")
        pane_command=$(get_pane_command "$pane_info")
        pane_target="${SESSION_NAME}:main_window.$i" # Target by index for simplicity

        if [[ -n "$pane_command" ]]; then
            echo "   Sending to '$pane_name' ($pane_target): $pane_command"
            tmux send-keys -t "$pane_target" "$pane_command" Enter
            sleep 0.5 # Small delay between commands
        else
            echo "   No command specified for pane '$pane_name'."
        fi
    done
    echo "✅ Startup commands sent."

    # 6. Provide connection information
    echo ""
    echo "🎉 tmux session '$SESSION_NAME' has been created and configured!"
    echo "🔗 To attach to the session, use:"
    echo "   tmux attach-session -t $SESSION_NAME"
    echo ""
    echo "ℹ️ Panes and their target identifiers (WindowName.Index):"
    window_name=$(tmux display-message -p -t "$SESSION_NAME" '#W') # Get the actual window name
    for i in "${!PANE_NAMES[@]}"; do
        pane_name_display="${PANE_NAMES[$i]}"
        echo "   - ${pane_name_display}: ${SESSION_NAME}:${window_name}.${i}"
    done
    echo ""
    echo "💡 Example: Send 'ls -l' to pane 'vv' (index 0):"
    echo "   tmux send-keys -t \"${SESSION_NAME}:${window_name}.0\" \"ls -l\" Enter"
    echo ""
}

# --- Stop Session Function ---
stop_session() {
    echo "🛑 Stopping the '$SESSION_NAME' tmux session..."

    # 1. Check if tmux is installed
    echo "🔎 Checking for tmux installation..."
    if ! command -v tmux &> /dev/null; then
        echo "❌ Error: tmux is not installed. Please install tmux first."
        exit 1
    fi
    echo "👍 tmux is installed."

    # 2. Check if the session exists
    echo "🔎 Checking if session '$SESSION_NAME' exists..."
    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "ℹ️ Session '$SESSION_NAME' is not currently running."
        exit 0
    fi
    echo "👍 Session '$SESSION_NAME' found."

    # 3. Send Ctrl+C to all panes in the main window to attempt graceful shutdown
    echo "⏳ Sending Ctrl+C to all panes in window 'main_window' of session '$SESSION_NAME'..."
    # Get the number of panes in the window
    num_panes=$(tmux list-panes -t "${SESSION_NAME}:main_window" -F "#{pane_index}" | wc -l)
    for i in $(seq 0 $(($num_panes - 1))); do
        pane_name_display="${PANE_NAMES[$i]:-Pane $i}" # Fallback if PANE_NAMES is shorter
        echo "   Sending Ctrl+C to pane $i ($pane_name_display)..."
        tmux send-keys -t "${SESSION_NAME}:main_window.$i" C-c
        sleep 0.2 # Small delay
    done
    echo "✅ Ctrl+C sent to all panes."

    echo "⏳ Waiting a moment for processes to terminate..."
    sleep 3 # Give processes some time to react to Ctrl+C

    # 4. Kill the session
    # echo "🔪 Killing tmux session '$SESSION_NAME'..."
    # if tmux kill-session -t "$SESSION_NAME"; then
    #     echo "✅ tmux session '$SESSION_NAME' has been successfully killed."
    # else
    #     echo "❌ Error: Failed to kill tmux session '$SESSION_NAME'. It might have already been closed or an issue occurred."
    # fi
}

# --- Main Script Logic ---

# Check if an argument is provided
if [ -z "$1" ]; then
    echo "📜 Usage: $0 <start|stop>"
    echo "   start : Starts and configures the tmux session '$SESSION_NAME'."
    echo "   stop : Stops all processes in and kills the tmux session '$SESSION_NAME'."
    exit 1
fi

# Process the argument
ACTION="$1"
case "$ACTION" in
    start)
        start_session
        ;;
    stop)
        stop_session
        ;;
    *)
        echo "❌ Error: Invalid action '$ACTION'."
        echo "📜 Usage: $0 <start|stop>"
        exit 1
        ;;
esac

exit 0