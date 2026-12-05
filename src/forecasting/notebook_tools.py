"""Shared sequential notebook execution and output capture."""

import io

import nbformat as nb
from IPython.core.interactiveshell import InteractiveShell
from IPython.display import Image, display
from IPython.utils.capture import capture_output


def execute_notebook(notebook):
    """Run cells in-process; no Jupyter kernel sockets are required."""
    import matplotlib.pyplot as plt

    InteractiveShell.instance()
    namespace = {"__name__": "__main__"}
    original = plt.show

    def show():
        for num in plt.get_fignums():
            figure = plt.figure(num)
            b = io.BytesIO()
            figure.savefig(b, format="png", dpi=120, bbox_inches="tight")
            display(Image(data=b.getvalue()))
            plt.close(figure)

    plt.show = show
    try:
        for i, cell in enumerate(
            (c for c in notebook.cells if c.cell_type == "code"), 1
        ):
            with capture_output() as captured:
                exec(
                    compile(cell.source, f"notebook_cell_{i}", "exec"),
                    namespace,
                )
            cell.execution_count = i
            cell.outputs = []
            for name in ("stdout", "stderr"):
                if getattr(captured, name):
                    cell.outputs.append(
                        nb.v4.new_output(
                            "stream", name=name, text=getattr(captured, name)
                        )
                    )
            for output in captured.outputs:
                cell.outputs.append(
                    nb.v4.new_output(
                        "display_data",
                        data=output.data,
                        metadata=output.metadata,
                    )
                )
            print("Executed cell", i, flush=True)
    finally:
        plt.show = original
