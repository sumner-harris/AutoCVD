import sys

from PyQt5 import QtWidgets

from .app import App


def main():
    if not QtWidgets.QApplication.instance():
        qapp = QtWidgets.QApplication(sys.argv)
    else:
        qapp = QtWidgets.QApplication.instance()
    window = App()
    qapp.setStyle("fusion")
    window.show()
    return qapp.exec_()


if __name__ == "__main__":
    sys.exit(main())
