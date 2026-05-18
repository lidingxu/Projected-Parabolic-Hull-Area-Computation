import json
from dataclasses import asdict
from image import classify_quadratic_image

def print_result(name, result):
    print(f"--- Example: {name} ---")
    print(f"Status: {result.status}")
    if result.status == "nonconvex":
        print(f"Shape Type: {result.shape_type}")
        print(f"Geometric Invariant Delta: {result.Delta}")
        print("Affine Map D:", result.D)
        print("Translation c:", result.c)
    else:
        print(f"Reason: {result.reason}")
        print("SDP Formulation:")
        print(json.dumps(result.sdp_formulation, indent=2))
    print("\n")

def run_examples():
    # 1. Nonconvex Case: Parabola
    # F(x) = (-x^2, x), which maps to the canonical parabola y_1 = -y_2^2
    res_parabola = classify_quadratic_image(
        Theta1=[[-1.0]], theta1=[0.0],
        Theta2=[[0.0]], theta2=[1.0],
    )
    print_result("Nonconvex Parabola", res_parabola)

    # 2. Nonconvex Case: Solid Parabolic Region
    # F(x_1, x_2) = (x_1^2 - x_2^2, x_2), mapping to the solid region y_1 >= -y_2^2
    res_solid = classify_quadratic_image(
        Theta1=[[1.0, 0.0], [0.0, -1.0]], theta1=[0.0, 0.0],
        Theta2=[[0.0, 0.0], [0.0, 0.0]], theta2=[0.0, 1.0],
    )
    print_result("Nonconvex Solid Parabolic Region", res_solid)

    # 3. Convex Case: Linearly Independent Outputs Yielding an SDP Formulation
    res_convex = classify_quadratic_image(
        Theta1=[[1.0, 0.0], [0.0, 0.0]], theta1=[0.0, 0.0],
        Theta2=[[0.0, 0.0], [0.0, 1.0]], theta2=[0.0, 0.0],
    )
    print_result("Convex Joint Range", res_convex)

if __name__ == "__main__":
    run_examples()
