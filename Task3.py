# Create a "Matrix Operations Tool" using Python and the NumPy library. The application should
# allow users to input matrices and perform operations like addition, subtraction,
# multiplication, transpose, and determinant calculation. Include an interactive interface to
# display results in a structured format.


import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np


# MATRIX OPERATIONS TOOL


def read_matrix(text):
    """Convert user input into a NumPy matrix."""

    rows = []

    for line in text.strip().splitlines():
        line = line.replace(",", " ").strip()

        if line:
            rows.append([float(x) for x in line.split()])

    if not rows:
        raise ValueError("Please enter a matrix.")

    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("All rows must have equal columns.")

    return np.array(rows, dtype=float)


def format_matrix(matrix):
    """Format matrix for display."""

    return np.array2string(
        matrix,
        precision=2,
        suppress_small=True
    )


def perform_operation():
    try:
        operation = operation_var.get()

        # Read Matrix A
        A = read_matrix(matrix_a.get("1.0", tk.END))

        # Operations that require only Matrix A
        if operation == "Transpose A":
            result = A.T

        elif operation == "Determinant A":

            if A.shape[0] != A.shape[1]:
                raise ValueError(
                    "Determinant requires a square matrix."
                )

            result = np.linalg.det(A)

        else:
            # Read Matrix B
            B = read_matrix(matrix_b.get("1.0", tk.END))

            if operation == "Addition":
                if A.shape != B.shape:
                    raise ValueError(
                        "Addition requires equal dimensions."
                    )

                result = np.add(A, B)

            elif operation == "Subtraction":
                if A.shape != B.shape:
                    raise ValueError(
                        "Subtraction requires equal dimensions."
                    )

                result = np.subtract(A, B)

            elif operation == "Multiplication":
                if A.shape[1] != B.shape[0]:
                    raise ValueError(
                        "Columns of A must equal rows of B."
                    )

                result = np.matmul(A, B)

            elif operation == "Transpose B":
                result = B.T

            elif operation == "Determinant B":

                if B.shape[0] != B.shape[1]:
                    raise ValueError(
                        "Determinant requires a square matrix."
                    )

                result = np.linalg.det(B)

            else:
                raise ValueError("Please select an operation.")

        # Display result
        result_box.config(state="normal")
        result_box.delete("1.0", tk.END)

        if np.isscalar(result):
            output = f"Result: {result:.4f}"
        else:
            output = format_matrix(result)

        result_box.insert(tk.END, output)
        result_box.config(state="disabled")

    except ValueError as error:
        messagebox.showerror("Input Error", str(error))

    except Exception as error:
        messagebox.showerror("Error", str(error))


def clear_all():
    matrix_a.delete("1.0", tk.END)
    matrix_b.delete("1.0", tk.END)

    result_box.config(state="normal")
    result_box.delete("1.0", tk.END)
    result_box.config(state="disabled")

    operation_var.set("Addition")


# GUI DESIGN

root = tk.Tk()

root.title("Matrix Operations Tool")
root.geometry("750x650")
root.configure(bg="#f2f4f7")
root.minsize(650, 580)

# Heading
title = tk.Label(
    root,
    text="MATRIX OPERATIONS TOOL",
    font=("Arial", 20, "bold"),
    bg="#f2f4f7",
    fg="#243b55"
)

title.pack(pady=15)

subtitle = tk.Label(
    root,
    text="Perform mathematical operations using NumPy",
    font=("Arial", 10),
    bg="#f2f4f7"
)

subtitle.pack(pady=2)

# Matrix input section
input_frame = tk.Frame(root, bg="#f2f4f7")
input_frame.pack(pady=15)

# Matrix A
frame_a = tk.Frame(input_frame, bg="white", padx=10, pady=10)
frame_a.grid(row=0, column=0, padx=10)

tk.Label(
    frame_a,
    text="Matrix A",
    font=("Arial", 12, "bold"),
    bg="white"
).pack(pady=5)

matrix_a = tk.Text(
    frame_a,
    width=25,
    height=8,
    font=("Consolas", 11),
    bd=1,
    relief="solid"
)

matrix_a.pack()

# Matrix B
frame_b = tk.Frame(input_frame, bg="white", padx=10, pady=10)
frame_b.grid(row=0, column=1, padx=10)

tk.Label(
    frame_b,
    text="Matrix B",
    font=("Arial", 12, "bold"),
    bg="white"
).pack(pady=5)

matrix_b = tk.Text(
    frame_b,
    width=25,
    height=8,
    font=("Consolas", 11),
    bd=1,
    relief="solid"
)

matrix_b.pack()

# Input instructions
instructions = tk.Label(
    root,
    text="Enter one row per line. Separate numbers using spaces or commas.",
    font=("Arial", 9),
    bg="#f2f4f7",
    fg="#555555"
)

instructions.pack()

# Operation selection
operation_frame = tk.Frame(root, bg="#f2f4f7")
operation_frame.pack(pady=15)

tk.Label(
    operation_frame,
    text="Select Operation:",
    font=("Arial", 11, "bold"),
    bg="#f2f4f7"
).grid(row=0, column=0, padx=10)

operation_var = tk.StringVar(value="Addition")

operations = [
    "Addition",
    "Subtraction",
    "Multiplication",
    "Transpose A",
    "Transpose B",
    "Determinant A",
    "Determinant B"
]

operation_menu = ttk.Combobox(
    operation_frame,
    textvariable=operation_var,
    values=operations,
    state="readonly",
    width=22
)

operation_menu.grid(row=0, column=1, padx=10)

# Buttons
button_frame = tk.Frame(root, bg="#f2f4f7")
button_frame.pack(pady=10)

calculate_button = tk.Button(
    button_frame,
    text="Calculate",
    command=perform_operation,
    bg="#2563eb",
    fg="white",
    font=("Arial", 11, "bold"),
    width=15,
    cursor="hand2"
)

calculate_button.grid(row=0, column=0, padx=10)

clear_button = tk.Button(
    button_frame,
    text="Clear",
    command=clear_all,
    bg="#dc2626",
    fg="white",
    font=("Arial", 11, "bold"),
    width=15,
    cursor="hand2"
)

clear_button.grid(row=0, column=1, padx=10)

# Result section
result_frame = tk.Frame(root, bg="white", padx=15, pady=10)
result_frame.pack(padx=25, pady=15, fill="both", expand=True)

tk.Label(
    result_frame,
    text="Calculation Result",
    font=("Arial", 13, "bold"),
    bg="white",
    fg="#243b55"
).pack(pady=5)

result_box = tk.Text(
    result_frame,
    height=8,
    font=("Consolas", 12),
    bg="#f8fafc",
    fg="#166534",
    bd=1,
    relief="solid"
)

result_box.pack(fill="both", expand=True)
result_box.config(state="disabled")

# Footer
footer = tk.Label(
    root,
    text="Developed using Python, NumPy and Tkinter",
    font=("Arial", 9),
    bg="#f2f4f7",
    fg="#777777"
)

footer.pack(pady=8)

# Start application
root.mainloop()
