"""Database snapshots run outside the GUI thread."""
from PyQt5.QtCore import QThread


class DatabaseBackupThread(QThread):
    def __init__(self, db_manager, target, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.target = target
        self.success = False
        self.error = ''
        self.cancelled = False

    def run(self):
        try:
            self.target = self.db_manager.backup_to(
                self.target, cancelled=self.isInterruptionRequested)
            self.success = True
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc)
