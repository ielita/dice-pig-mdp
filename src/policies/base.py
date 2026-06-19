from abc import ABC, abstractmethod


class Policy(ABC):
    """Kelas abstrak untuk strategi permainan Pig."""

    name: str  # nama strategi, di-set oleh subclass

    @abstractmethod
    def action(self, i: int, j: int, k: int) -> str:
        """Tentukan aksi untuk state saat ini.

        Args:
            i: skor permanen pemain aktif
            j: skor permanen lawan
            k: turn total (poin belum di-bank di giliran ini)

        Returns:
            "roll" atau "hold"
        """
        ...
