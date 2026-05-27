from tools.bash import BashTool
from tools.read import ReadTool


def get_default_tools() -> list[object]:
    return [BashTool(), ReadTool()]
