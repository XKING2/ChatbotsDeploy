import time

from util.terminal_report import terminal_note


class RateLimiter:
    """Keep outbound model requests within the configured request window."""

    def __init__(self, max_requests=5, period=60):
        self.max_requests = max_requests
        self.period = period
        self.requests = []

    def wait(self):
        now = time.time()
        self.requests = [
            timestamp
            for timestamp in self.requests
            if now - timestamp < self.period
        ]

        if len(self.requests) >= self.max_requests:
            sleep_time = self.period - (now - self.requests[0]) + 1
            if sleep_time > 0:
                terminal_note(
                    f"Batas permintaan sementara tercapai. Chatbot menunggu "
                    f"{sleep_time:.1f} detik sebelum menghubungi AI kembali.",
                    level="warning",
                )
                time.sleep(sleep_time)

            now = time.time()
            self.requests = [
                timestamp
                for timestamp in self.requests
                if now - timestamp < self.period
            ]

        self.requests.append(time.time())
