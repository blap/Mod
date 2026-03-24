"""
Async Multimodal Processing Manager for Qwen3-VL-2B.

Provides asynchronous processing of multimodal inputs using threading
for improved throughput when processing multiple requests.

Features:
- Thread-safe request queue
- Background processing worker
- Batch processing support
- Progress tracking

Usage:
    >>> manager = Qwen3VL2BAsyncMultimodalManager(model)
    >>> manager.start()
    >>> result = manager.submit_request(text, image)
    >>> manager.stop()
"""

import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Union

from inference_pio.core.engine.backend import Tensor

logger = logging.getLogger(__name__)


class AsyncRequest:
    """Represents an async processing request."""

    def __init__(
        self,
        request_id: int,
        text_input: Optional[str] = None,
        image_input: Optional[Union[Tensor, List[float]]] = None,
        callback: Optional[Callable[[Any], None]] = None,
    ):
        self.request_id = request_id
        self.text_input = text_input
        self.image_input = image_input
        self.callback = callback
        self.timestamp = time.time()
        self.future: Optional[Future] = None


class AsyncResult:
    """Represents an async processing result."""

    def __init__(
        self,
        request_id: int,
        result: Any,
        success: bool = True,
        errorr: Optional[str] = None,
        processing_time: float = 0.0,
    ):
        self.request_id = request_id
        self.result = result
        self.success = success
        self.errorr = errorr
        self.processing_time = processing_time
        self.timestamp = time.time()


class Qwen3VL2BAsyncMultimodalManager:
    """
    Manages asynchronous processing of multimodal inputs.

    Uses a thread pool executor to process multiple requests concurrently,
    improving throughput for batch processing scenarios.

    Attributes:
        model: The Qwen3VL2BModel instance to use for processing
        max_workers: Maximum number of concurrent worker threads
        queue_size: Maximum size of the request queue
    """

    def __init__(self, model: Optional[Any] = None, max_workers: int = 4, queue_size: int = 100):
        """
        Initialize the async multimodal manager.

        Args:
            model: Qwen3VL2BModel instance for processing
            max_workers: Maximum concurrent workers (default: 4)
            queue_size: Maximum queue size (default: 100)
        """
        self.model = model
        self.max_workers = max_workers
        self.queue_size = queue_size

        self._executor: Optional[ThreadPoolExecutor] = None
        self._request_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._results: Dict[int, AsyncResult] = {}
        self._is_running = False
        self._request_counter = 0
        self._lock = threading.Lock()

        logger.info(
            f"AsyncMultimodalManager initialized "
            f"(workers={max_workers}, queue_size={queue_size})"
        )

    def start(self) -> None:
        """
        Start the async processing engine.

        Creates the thread pool executor for concurrent processing.
        """
        if self._is_running:
            logger.warning("Async manager already running")
            return

        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._is_running = True
        logger.info(f"Async manager started with {self.max_workers} workers")

    def stop(self, wait: bool = True) -> None:
        """
        Stop the async processing engine.

        Args:
            wait: If True, wait for pending requests to complete
        """
        if not self._is_running:
            return

        self._is_running = False

        if self._executor:
            logger.info("Stopping async manager...")
            self._executor.shutdown(wait=wait)
            self._executor = None
            logger.info("Async manager stopped")

    def submit_request(
        self,
        text_input: Optional[str] = None,
        image_input: Optional[Union[Tensor, List[float]]] = None,
        callback: Optional[Callable[[Any], None]] = None,
    ) -> int:
        """
        Submit a request for async processing.

        Args:
            text_input: Input text prompt
            image_input: Input image (Tensor or list of floats)
            callback: Optional callback function for result

        Returns:
            Request ID for tracking
        """
        if not self._is_running:
            logger.warning("Async manager not running, processing synchronously")
            return self._process_synchronous(text_input, image_input)

        with self._lock:
            self._request_counter += 1
            request_id = self._request_counter

        request = AsyncRequest(
            request_id=request_id, text_input=text_input, image_input=image_input, callback=callback
        )

        try:
            self._request_queue.put_nowait(request)
            request.future = self._executor.submit(self._process_request, request)
            logger.debug(f"Request {request_id} submitted to queue")
        except queue.Full:
            logger.warning("Request queue full, processing synchronously")
            return self._process_synchronous(text_input, image_input)

        return request_id

    def _process_synchronous(
        self,
        text_input: Optional[str] = None,
        image_input: Optional[Union[Tensor, List[float]]] = None,
    ) -> int:
        """Process request synchronously when async is not available."""
        start_time = time.time()

        with self._lock:
            self._request_counter += 1
            request_id = self._request_counter

        try:
            result = self._execute_processing(text_input, image_input)
            processing_time = time.time() - start_time

            async_result = AsyncResult(
                request_id=request_id, result=result, success=True, processing_time=processing_time
            )

            with self._lock:
                self._results[request_id] = async_result

            logger.info(f"Synchronous request {request_id} completed in {processing_time:.3f}s")

        except Exception as e:
            logger.errorr(f"Synchronous request {request_id} failed: {e}")
            async_result = AsyncResult(
                request_id=request_id,
                result=None,
                success=False,
                errorr=str(e),
                processing_time=time.time() - start_time,
            )
            with self._lock:
                self._results[request_id] = async_result

        return request_id

    def _process_request(self, request: AsyncRequest) -> Optional[AsyncResult]:
        """
        Process a single request (worker method).

        Args:
            request: AsyncRequest to process

        Returns:
            AsyncResult or None
        """
        start_time = time.time()

        try:
            result = self._execute_processing(request.text_input, request.image_input)

            processing_time = time.time() - start_time

            async_result = AsyncResult(
                request_id=request.request_id,
                result=result,
                success=True,
                processing_time=processing_time,
            )

            with self._lock:
                self._results[request.request_id] = async_result

            if request.callback:
                try:
                    request.callback(async_result)
                except Exception as e:
                    logger.warning(f"Callback errorr for request {request.request_id}: {e}")

            logger.debug(f"Request {request.request_id} completed " f"in {processing_time:.3f}s")

            return async_result

        except Exception as e:
            logger.errorr(f"Request {request.request_id} failed: {e}")

            async_result = AsyncResult(
                request_id=request.request_id,
                result=None,
                success=False,
                errorr=str(e),
                processing_time=time.time() - start_time,
            )

            with self._lock:
                self._results[request.request_id] = async_result

            return async_result

    def _execute_processing(
        self,
        text_input: Optional[str] = None,
        image_input: Optional[Union[Tensor, List[float]]] = None,
    ) -> Any:
        """
        Execute the actual processing logic.

        Args:
            text_input: Input text
            image_input: Input image

        Returns:
            Processing result
        """
        if not self.model:
            raise RuntimeError("Model not set in async manager")

        # Process text-only request
        if text_input and not image_input:
            if hasattr(self.model, "generate"):
                return self.model.generate_text(text_input)
            else:
                return f"Processed: {text_input}"

        # Process multimodal request
        elif text_input and image_input:
            if hasattr(self.model, "generate"):
                # Convert image to tensor if needed
                if isinstance(image_input, list):
                    image_tensor = Tensor([1, len(image_input)])
                    image_tensor.load(image_input)
                else:
                    image_tensor = image_input

                return self.model.generate(text_input, pixel_values=image_tensor)
            else:
                return f"Processed multimodal: {text_input}"

        # Image-only request
        elif image_input:
            if hasattr(self.model, "encode_image"):
                return self.model.encode_image(image_input)
            else:
                return "Image encoded"

        else:
            raise ValueError("No input provided")

    def get_result(self, request_id: int, timeout: Optional[float] = None) -> Optional[AsyncResult]:
        """
        Get result for a specific request.

        Args:
            request_id: Request ID to get result for
            timeout: Maximum time to wait for result (None = no wait)

        Returns:
            AsyncResult or None if not found
        """
        with self._lock:
            result = self._results.get(request_id)

        if result is None and timeout is not None:
            # Wait for result if timeout specified
            start_time = time.time()
            while time.time() - start_time < timeout:
                with self._lock:
                    result = self._results.get(request_id)
                if result is not None:
                    return result
                time.sleep(0.01)

        return result

    def get_pending_requests(self) -> List[int]:
        """
        Get list of pending request IDs.

        Returns:
            List of request IDs that are still processing
        """
        with self._lock:
            completed = set(self._results.keys())

        pending = []
        for i in range(1, self._request_counter + 1):
            if i not in completed:
                pending.append(i)

        return pending

    def get_stats(self) -> Dict[str, Any]:
        """
        Get processing statistics.

        Returns:
            Dictionary with stats:
            - total_requests: Total requests submitted
            - completed_requests: Requests with results
            - pending_requests: Requests still processing
            - queue_size: Current queue depth
            - is_running: Whether manager is running
        """
        with self._lock:
            completed = len(self._results)
            successful = sum(1 for r in self._results.values() if r.success)

        return {
            "total_requests": self._request_counter,
            "completed_requests": completed,
            "successful_requests": successful,
            "failed_requests": completed - successful,
            "pending_requests": self._request_counter - completed,
            "queue_size": self._request_queue.qsize(),
            "is_running": self._is_running,
        }

    def clear_results(self) -> int:
        """
        Clear stored results to free memory.

        Returns:
            Number of results cleared
        """
        with self._lock:
            count = len(self._results)
            self._results.clear()

        logger.debug(f"Cleared {count} results")
        return count


def apply_async_multimodal_processing_to_model(
    model: Any, config: Optional[Dict[str, Any]] = None
) -> Qwen3VL2BAsyncMultimodalManager:
    """
    Attach async manager to a model instance.

    Args:
        model: Qwen3VL2BModel instance
        config: Optional configurestion dict

    Returns:
        Configured Qwen3VL2BAsyncMultimodalManager
    """
    max_workers = config.get("max_workers", 4) if config else 4
    queue_size = config.get("queue_size", 100) if config else 100

    manager = Qwen3VL2BAsyncMultimodalManager(
        model=model, max_workers=max_workers, queue_size=queue_size
    )
    model.async_manager = manager

    logger.info(
        f"Async manager attached to model " f"(workers={max_workers}, queue_size={queue_size})"
    )

    return manager


def create_async_multimodal_engine(
    model: Optional[Any] = None, max_workers: int = 4, queue_size: int = 100
) -> Qwen3VL2BAsyncMultimodalManager:
    """
    Factory function to create async multimodal engine.

    Args:
        model: Qwen3VL2BModel instance
        max_workers: Maximum concurrent workers
        queue_size: Maximum queue size

    Returns:
        Configured Qwen3VL2BAsyncMultimodalManager
    """
    return Qwen3VL2BAsyncMultimodalManager(
        model=model, max_workers=max_workers, queue_size=queue_size
    )


__all__ = [
    "AsyncRequest",
    "AsyncResult",
    "Qwen3VL2BAsyncMultimodalManager",
    "apply_async_multimodal_processing_to_model",
    "create_async_multimodal_engine",
]
