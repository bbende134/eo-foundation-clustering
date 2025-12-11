"""
Milvus Retry Helper - Handles connection failures with Docker restart capability.

This module provides retry logic for Milvus operations, with state persistence
and automatic Docker container restart when connections fail.
"""

import subprocess
import time
import pickle
import os
from functools import wraps
from typing import Callable, Any, Optional, TypeVar, Dict
from pymilvus import connections, utility
from pymilvus.exceptions import MilvusException

# State file for saving progress
DEFAULT_STATE_FILE = "/tmp/milvus_processing_state.pkl"

# Docker container name
MILVUS_CONTAINER = "milvus_dev-standalone"

# Retry configuration
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 30  # seconds
MILVUS_HOST = "localhost"
MILVUS_PORT = 19530


def start_milvus_docker() -> bool:
    """
    Start the Milvus Docker container.
    
    Returns:
        bool: True if container started successfully, False otherwise.
    """
    print(f"Starting Milvus Docker container: {MILVUS_CONTAINER}...")
    try:
        result = subprocess.run(
            ["docker", "start", MILVUS_CONTAINER],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode == 0:
            print(f"  Docker container started successfully")
            return True
        else:
            print(f"  Failed to start container: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"  Timeout starting container")
        return False
    except Exception as e:
        print(f"  Error starting container: {e}")
        return False


def wait_for_milvus(timeout: int = 120) -> bool:
    """
    Wait for Milvus to be ready after container start.
    
    Args:
        timeout: Maximum seconds to wait.
        
    Returns:
        bool: True if Milvus is ready, False if timeout.
    """
    print(f"Waiting for Milvus to be ready (timeout: {timeout}s)...")
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            # Disconnect first to ensure fresh connection
            try:
                connections.disconnect("default")
            except:
                pass
            
            # Try to connect
            connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
            
            # Verify connection by listing collections
            utility.list_collections()
            print(f"  Milvus is ready!")
            return True
            
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"  Not ready yet ({elapsed:.0f}s): {type(e).__name__}")
            time.sleep(5)
    
    print(f"  Timeout waiting for Milvus")
    return False


def restart_milvus_and_reconnect() -> bool:
    """
    Restart Milvus Docker container and wait for it to be ready.
    
    Returns:
        bool: True if Milvus is ready after restart, False otherwise.
    """
    print("\n" + "="*60)
    print("MILVUS RECOVERY: Restarting Docker container")
    print("="*60 + "\n")
    
    # Disconnect existing connection
    try:
        connections.disconnect("default")
    except:
        pass
    
    # Start the container
    if not start_milvus_docker():
        return False
    
    # Wait for Milvus to be ready
    if not wait_for_milvus():
        return False
    
    print("\n" + "="*60)
    print("MILVUS RECOVERY: Successfully reconnected!")
    print("="*60 + "\n")
    
    return True


def save_state(state: Dict[str, Any], state_file: str = DEFAULT_STATE_FILE) -> None:
    """
    Save processing state to a pickle file.
    
    Args:
        state: Dictionary containing the current processing state.
        state_file: Path to save the state file.
    """
    with open(state_file, 'wb') as f:
        pickle.dump(state, f)
    print(f"  State saved to {state_file}")


def load_state(state_file: str = DEFAULT_STATE_FILE) -> Optional[Dict[str, Any]]:
    """
    Load processing state from a pickle file.
    
    Args:
        state_file: Path to the state file.
        
    Returns:
        The saved state dictionary, or None if file doesn't exist.
    """
    if os.path.exists(state_file):
        with open(state_file, 'rb') as f:
            state = pickle.load(f)
        print(f"  State loaded from {state_file}")
        return state
    return None


def clear_state(state_file: str = DEFAULT_STATE_FILE) -> None:
    """
    Remove the state file after successful completion.
    
    Args:
        state_file: Path to the state file.
    """
    if os.path.exists(state_file):
        os.remove(state_file)
        print(f"  State file cleared: {state_file}")


def is_connection_error(exception: Exception) -> bool:
    """
    Check if an exception is a Milvus connection error that warrants restart.
    
    Args:
        exception: The exception to check.
        
    Returns:
        bool: True if this is a recoverable connection error.
    """
    error_str = str(exception).lower()
    connection_keywords = [
        "connection refused",
        "failed to connect",
        "unavailable",
        "statuscode.unavailable",
        "grpc",
        "rpc",
        "inactive",
        "connection reset",
        "retry run out",
    ]
    return any(keyword in error_str for keyword in connection_keywords)


T = TypeVar('T')


def with_milvus_retry(
    func: Optional[Callable[..., T]] = None,
    *,
    max_retries: int = MAX_RETRIES,
    state_key: Optional[str] = None,
    state_file: str = DEFAULT_STATE_FILE
) -> Callable[..., T]:
    """
    Decorator that adds Milvus retry logic with Docker restart capability.
    
    Usage:
        @with_milvus_retry
        def my_milvus_function():
            ...
        
        @with_milvus_retry(max_retries=5)
        def my_other_function():
            ...
    
    Args:
        func: The function to wrap.
        max_retries: Maximum number of retry attempts.
        state_key: Key for state persistence (if None, no state saving).
        state_file: Path to state file for persistence.
        
    Returns:
        Wrapped function with retry logic.
    """
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                    
                except MilvusException as e:
                    last_exception = e
                    
                    if not is_connection_error(e):
                        # Not a connection error, re-raise immediately
                        raise
                    
                    if attempt >= max_retries:
                        print(f"\nAll {max_retries + 1} attempts failed. Giving up.")
                        raise
                    
                    print(f"\nMilvus connection error (attempt {attempt + 1}/{max_retries + 1}):")
                    print(f"  {type(e).__name__}: {str(e)[:200]}...")
                    
                    # Save state if configured
                    if state_key and hasattr(fn, '__self__'):
                        # Method - try to access instance state
                        pass  # State saving should be done by caller
                    
                    # Attempt Docker restart
                    if restart_milvus_and_reconnect():
                        print(f"Retrying {fn.__name__}...")
                        continue
                    else:
                        print("Failed to recover Milvus. Giving up.")
                        raise
                        
                except Exception as e:
                    # Check if it's a connection-related error from other sources
                    if is_connection_error(e):
                        last_exception = e
                        
                        if attempt >= max_retries:
                            print(f"\nAll {max_retries + 1} attempts failed. Giving up.")
                            raise
                        
                        print(f"\nConnection error (attempt {attempt + 1}/{max_retries + 1}):")
                        print(f"  {type(e).__name__}: {str(e)[:200]}...")
                        
                        if restart_milvus_and_reconnect():
                            print(f"Retrying {fn.__name__}...")
                            continue
                        else:
                            print("Failed to recover Milvus. Giving up.")
                            raise
                    else:
                        # Not a connection error, re-raise
                        raise
            
            # Should not reach here, but just in case
            if last_exception:
                raise last_exception
                
        return wrapper
    
    # Handle both @with_milvus_retry and @with_milvus_retry() usage
    if func is not None:
        return decorator(func)
    return decorator


class MilvusRetryContext:
    """
    Context manager for Milvus operations with retry and state persistence.
    
    Usage:
        with MilvusRetryContext(state_file="/tmp/my_state.pkl") as ctx:
            # Load saved state if any
            state = ctx.load_state() or {"progress": 0}
            
            for i in range(state["progress"], 100):
                # Do Milvus operations
                result = ctx.execute(some_milvus_operation, args)
                
                # Save progress periodically
                state["progress"] = i
                ctx.save_state(state)
            
            # Clear state on success
            ctx.clear_state()
    """
    
    def __init__(
        self,
        state_file: str = DEFAULT_STATE_FILE,
        max_retries: int = MAX_RETRIES,
        auto_connect: bool = True
    ):
        self.state_file = state_file
        self.max_retries = max_retries
        self.auto_connect = auto_connect
        self._state: Optional[Dict[str, Any]] = None
    
    def __enter__(self) -> "MilvusRetryContext":
        if self.auto_connect:
            self._ensure_connected()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        # Don't suppress exceptions
        return False
    
    def _ensure_connected(self) -> None:
        """Ensure Milvus connection is active."""
        try:
            connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
            utility.list_collections()
        except Exception:
            if not restart_milvus_and_reconnect():
                raise RuntimeError("Failed to connect to Milvus")
    
    def execute(self, func: Callable[..., T], *args, **kwargs) -> T:
        """
        Execute a function with retry logic.
        
        Args:
            func: Function to execute.
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.
            
        Returns:
            The function's return value.
        """
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                return func(*args, **kwargs)
                
            except Exception as e:
                last_exception = e
                
                if not is_connection_error(e):
                    raise
                
                if attempt >= self.max_retries:
                    print(f"\nAll {self.max_retries + 1} attempts failed.")
                    raise
                
                print(f"\nMilvus error (attempt {attempt + 1}/{self.max_retries + 1}):")
                print(f"  {type(e).__name__}: {str(e)[:200]}...")
                
                # Save current state before restart
                if self._state is not None:
                    self.save_state(self._state)
                
                if restart_milvus_and_reconnect():
                    continue
                else:
                    raise RuntimeError("Failed to recover Milvus")
        
        if last_exception:
            raise last_exception
    
    def save_state(self, state: Dict[str, Any]) -> None:
        """Save processing state."""
        self._state = state
        save_state(state, self.state_file)
    
    def load_state(self) -> Optional[Dict[str, Any]]:
        """Load saved processing state."""
        self._state = load_state(self.state_file)
        return self._state
    
    def clear_state(self) -> None:
        """Clear saved state after successful completion."""
        self._state = None
        clear_state(self.state_file)


# Test function
def test_docker_restart():
    """Test if the Docker restart functionality works."""
    print("Testing Milvus Docker restart capability...")
    
    # First, try to stop Milvus (if running)
    print("\n1. Stopping Milvus container (if running)...")
    result = subprocess.run(
        ["docker", "stop", MILVUS_CONTAINER],
        capture_output=True,
        text=True
    )
    print(f"   Stop result: {result.stdout.strip() or result.stderr.strip()}")
    
    time.sleep(2)
    
    # Now test the restart function
    print("\n2. Testing restart_milvus_and_reconnect()...")
    success = restart_milvus_and_reconnect()
    
    if success:
        print("\n✓ SUCCESS: Docker restart and reconnect works!")
        
        # Verify by listing collections
        try:
            collections = utility.list_collections()
            print(f"  Available collections: {collections}")
        except Exception as e:
            print(f"  Warning: Could not list collections: {e}")
    else:
        print("\n✗ FAILED: Could not restart Milvus")
        return False
    
    return True


if __name__ == "__main__":
    test_docker_restart()
