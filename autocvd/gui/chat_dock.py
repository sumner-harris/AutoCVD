"""In-application chat dock for agent-driven control."""

from __future__ import annotations

import html

from PyQt5 import QtCore, QtWidgets

from autocvd.agent import create_default_session


class _ChatWorker(QtCore.QThread):
    reply_ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, session, message_text: str = "", approve: bool = False, parent=None):
        super().__init__(parent)
        self.session = session
        self.message_text = message_text
        self.approve = approve

    def run(self):
        try:
            reply = self.session.send(self.message_text, approve=self.approve)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.reply_ready.emit(reply)


class AgentChatDock(QtWidgets.QDockWidget):
    """ChatGPT-style dock widget for AutoCVD control."""

    def __init__(self, parent=None, *, system=None):
        super().__init__("Agent Chat", parent)
        self.setObjectName("AgentChatDock")
        self.setAllowedAreas(
            QtCore.Qt.RightDockWidgetArea
            | QtCore.Qt.LeftDockWidgetArea
            | QtCore.Qt.BottomDockWidgetArea
        )
        self._worker = None
        self._pending_reply = None
        self._session = create_default_session(system=system)

        container = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)

        self.transcript = QtWidgets.QTextBrowser(container)
        self.transcript.setOpenExternalLinks(False)
        self.transcript.setReadOnly(True)
        layout.addWidget(self.transcript, stretch=1)

        self.pending_label = QtWidgets.QLabel("", container)
        self.pending_label.setWordWrap(True)
        self.pending_label.hide()
        layout.addWidget(self.pending_label)

        self.input_box = QtWidgets.QPlainTextEdit(container)
        self.input_box.setPlaceholderText("Ask AutoCVD to inspect state, plan a run, or execute an experiment.")
        self.input_box.setMaximumHeight(110)
        layout.addWidget(self.input_box)

        controls = QtWidgets.QHBoxLayout()
        self.send_button = QtWidgets.QPushButton("Send", container)
        self.approve_button = QtWidgets.QPushButton("Approve", container)
        self.cancel_button = QtWidgets.QPushButton("Cancel Pending", container)
        self.clear_button = QtWidgets.QPushButton("Clear", container)
        self.approve_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.send_button)
        controls.addWidget(self.approve_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        controls.addWidget(self.clear_button)
        layout.addLayout(controls)

        self.status_label = QtWidgets.QLabel("Ready.", container)
        layout.addWidget(self.status_label)

        self.setWidget(container)

        self.send_button.clicked.connect(self._on_send_clicked)
        self.approve_button.clicked.connect(self._on_approve_clicked)
        self.cancel_button.clicked.connect(self._on_cancel_clicked)
        self.clear_button.clicked.connect(self._on_clear_clicked)

        self._append_message(
            "assistant",
            "AutoCVD agent chat is ready. I can inspect the instrument, plan experiments, and execute approved actions.",
        )

    def shutdown(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)

    def _append_message(self, role: str, text: str):
        role_label = "You" if role == "user" else "AutoCVD"
        safe_text = html.escape(text).replace("\n", "<br>")
        self.transcript.append(f"<p><b>{role_label}:</b><br>{safe_text}</p>")
        self.transcript.verticalScrollBar().setValue(self.transcript.verticalScrollBar().maximum())

    def _set_busy(self, busy: bool):
        self.send_button.setEnabled(not busy)
        self.input_box.setEnabled(not busy)
        self.approve_button.setEnabled((not busy) and bool(self._pending_reply and self._pending_reply.pending_approval))
        self.cancel_button.setEnabled((not busy) and bool(self._pending_reply and self._pending_reply.pending_approval))
        self.status_label.setText("Working..." if busy else "Ready.")

    def _start_worker(self, *, message_text: str = "", approve: bool = False):
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = _ChatWorker(self._session, message_text=message_text, approve=approve, parent=self)
        self._worker.reply_ready.connect(self._on_reply_ready)
        self._worker.failed.connect(self._on_worker_failed)
        self._set_busy(True)
        self._worker.start()

    def _on_send_clicked(self):
        text = self.input_box.toPlainText().strip()
        if not text:
            return
        self.input_box.clear()
        self._append_message("user", text)
        self._start_worker(message_text=text, approve=False)

    def _on_approve_clicked(self):
        self._append_message("user", "Approve the pending action.")
        self._start_worker(approve=True)

    def _on_cancel_clicked(self):
        reply = self._session.cancel_pending()
        self._pending_reply = None
        self.pending_label.hide()
        self._append_message("assistant", reply.text)
        self._set_busy(False)

    def _on_clear_clicked(self):
        reply = self._session.clear()
        self._pending_reply = None
        self.pending_label.hide()
        self.transcript.clear()
        self._append_message("assistant", reply.text)
        self._set_busy(False)

    def _on_reply_ready(self, reply):
        self._pending_reply = reply if reply.pending_approval else None
        self._append_message("assistant", reply.text)
        if reply.tool_notes:
            self._append_message("assistant", "Executed tools:\n" + "\n".join(f"- {note}" for note in reply.tool_notes))
        if reply.pending_approval and reply.pending_actions:
            self.pending_label.setText(
                "Pending approval:\n" + "\n".join(f"- {action}" for action in reply.pending_actions)
            )
            self.pending_label.show()
        else:
            self.pending_label.hide()
        self._set_busy(False)

    def _on_worker_failed(self, message: str):
        self._append_message("assistant", f"Error: {message}")
        self._set_busy(False)
