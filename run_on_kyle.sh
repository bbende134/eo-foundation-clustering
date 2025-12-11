#!/bin/bash
set -e

# Load environment variables from .env
if [ -f .env ]; then
    export $(cat .env | xargs)
fi

REMOTE_USER="bende"
REMOTE_HOST="Kyle"
REMOTE_DIR="~/ida-hw-remote"

# Simple arg parser to handle --install and script args
DO_INSTALL=false
SCRIPT_ARGS=""
SCRIPT_TO_RUN="main.py"
FIRST_ARG_IS_SCRIPT=false

# Pre-scan first argument to see if it's a python script
if [[ "$1" == *.py ]]; then
    SCRIPT_TO_RUN="$1"
    FIRST_ARG_IS_SCRIPT=true
    shift # consume script name
fi

# Process remaining arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --install)
      DO_INSTALL=true
      shift # consume flag
      ;;
    *.py)
      # If we haven't set the script yet (and didn't just consume it above), take it.
      # This handles the case: ./script.sh --install my_script.py
      if [ "$FIRST_ARG_IS_SCRIPT" = false ] && [ "$SCRIPT_TO_RUN" = "main.py" ]; then
          SCRIPT_TO_RUN="$1"
          FIRST_ARG_IS_SCRIPT=true
      else
          SCRIPT_ARGS="$SCRIPT_ARGS $1"
      fi
      shift
      ;;
    *)
      SCRIPT_ARGS="$SCRIPT_ARGS $1"
      shift
      ;;
  esac
done

# Function to add SSH key using SSH_ASKPASS
add_ssh_key() {
    local KEY_PATH="${SSH_KEY_PATH/#\~/$HOME}"
    local KEY_NAME=$(basename "$KEY_PATH")

    if ssh-add -l | grep -q "$KEY_NAME"; then
        echo "✅ SSH key '$KEY_NAME' is already active."
        return 0
    fi

    echo "=== Adding SSH key to agent... ==="
    
    if [ -n "$SSH_PASSPHRASE" ]; then
        # Create a temporary script that just echoes the passphrase
        local ASKPASS_SCRIPT="./.ssh_askpass_helper.sh"
        echo "#!/bin/bash" > "$ASKPASS_SCRIPT"
        echo "echo \"$SSH_PASSPHRASE\"" >> "$ASKPASS_SCRIPT"
        chmod +x "$ASKPASS_SCRIPT"

        # Set environment variables to force ssh-add to use our script
        export SSH_ASKPASS="$PWD/$ASKPASS_SCRIPT"
        export SSH_ASKPASS_REQUIRE=force  # For newer OpenSSH
        export DISPLAY=":0"               # Legacy trigger for macOS

        # Run ssh-add with stdin closed (< /dev/null) to force askpass
        ssh-add "$KEY_PATH" < /dev/null

        # Cleanup
        rm "$ASKPASS_SCRIPT"
        unset SSH_ASKPASS SSH_ASKPASS_REQUIRE DISPLAY
        
        echo "Key added successfully."
    else
        echo "⚠️  No SSH_PASSPHRASE found. Attempting manual add..."
        ssh-add "$KEY_PATH"
    fi
}

# Try to add the key
add_ssh_key

echo "=== Preparing to run $SCRIPT_TO_RUN with args: '$SCRIPT_ARGS' on $REMOTE_HOST... ==="

echo "=== Syncing files to $REMOTE_HOST... ==="
# Exclude heavy local environments, git history, and lock file
rsync -avz --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude 'uv.lock' ./ $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/

echo "=== Running workload on $REMOTE_HOST... ==="
ssh -t $REMOTE_USER@$REMOTE_HOST << EOF
    set -e
    
    if ! command -v uv &> /dev/null; then
        echo "uv not found, installing..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        source $HOME/.cargo/env
    fi

    cd $REMOTE_DIR
    
    # Swap pyproject.toml with the remote specific one if it exists
    if [ -f "pyproject.kyle.toml" ]; then
        echo "Swapping pyproject.toml with remote configuration..."
        cp pyproject.kyle.toml pyproject.toml
    fi
    
    # Only sync/install if requested or if venv is missing
    if [ "$DO_INSTALL" = true ] || [ ! -d ".venv" ]; then
        echo "Installing/Updating dependencies (this might take a moment to resolve)..."
        # We use --frozen=false because we didn't send the lock file
        uv sync
    else
        echo "Skipping explicit dependency sync (use --install to force)."
    fi
    
    echo "Running $SCRIPT_TO_RUN $SCRIPT_ARGS..."
    uv run "$SCRIPT_TO_RUN" $SCRIPT_ARGS
EOF

echo "=== Syncing plots back to local machine... ==="
rsync -avz $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/plots/ ./plots/

echo "=== Done! ==="