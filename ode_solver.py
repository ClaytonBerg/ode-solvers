import numpy as np
import matplotlib.pyplot as plt
from typing import Callable

def Euler(f: Callable[[float, float], float],
          t0: float, 
          tf: float,
          y0: any, 
          n: int = 1) -> (np.ndarray, np.ndarray):
    """
    Compute the solution of the ODE dy/dt = f(t, y) using the Euler method starting
    from the initial condition (t0, y0) and a time step of h ((tf-t0)/n) until tf. 
    Can think of t0 being a and tf being b. 
    Return:
        t : array of time points
        y : array of solution values at corresponding time points
    Example:
        def f(t, y):
            return 2*t*y
    t, y = Euler(f, t0=1, y0=3, tf=5, n=8)
    """
    h = (tf - t0) / n
    t = np.linspace(t0, tf, n+1)
    y0 = np.atleast_1d(y0)
    y = np.zeros((n+1, len(y0)))
    y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h * f(t[i], y[i])
    return t, y

def TestEuler():
    # Test case: dy/dt = y, y(0) = 1. Solution is y = e^t.
    def f(t, y):
        return y
    
    t, y = Euler(f, t0=0, y0=1, tf=2, n=4)
    t1, y1 = Euler(f, t0=0, y0=1, tf=2, n=8)
    t2, y2 = Euler(f, t0=0, y0=1, tf=2, n=16)
    y_exact = np.exp(2)
    error = np.abs(y[-1, 0] - y_exact)
    error1 = np.abs(y1[-1, 0] - y_exact)
    error2 = np.abs(y2[-1, 0] - y_exact)
    print(f"Function: dy/dt = y, Initial condition: y(0) = 1, Time interval: [0, 2]")
    print(f"Exact solution at t=2: {y_exact:.4f}")
    print(f"Euler method with n=4: y(2) = {y[-1, 0]:.4f}, error = {error:.4f}")
    print(f"Euler method with n=8: y(2) = {y1[-1, 0]:.4f}, error = {error1:.4f}")
    print(f"Euler method with n=16: y(2) = {y2[-1, 0]:.4f}, error = {error2:.4f}")
    print("Test passed." if error1 < error and error2 < error1 else "Test failed.")

def rungekutta4(f: Callable[[float, float], float],
        t0: float, 
        tf: float, 
        y0: any, 
        n: int = 1) -> (np.ndarray, np.ndarray):
    """
    Compute the solution of the ODE dy/dt = f(t, y) using the 4th order Runge-Kutta method starting
    from the initial condition (t0, y0) and a time step of h ((tf-t0)/n) until tf. 
    Can think of t0 being a and tf being b. 
    Return:
        t : array of time points
        y : array of solution values at corresponding time points
    Example:
        def f(t, y):
            return 2*t*y
    t, y = rungekutta4(f, t0=1, y0=3, tf=5, n=8)
    """
    h = (tf - t0) / n
    t = np.linspace(t0, tf, n+1)
    y0 = np.atleast_1d(y0)
    y = np.zeros((n+1, len(y0)))
    y[0] = y0
    for i in range(n):
        k1 = h * f(t[i], y[i])
        k2 = h * f(t[i] + h/2, y[i] + k1/2)
        k3 = h * f(t[i] + h/2, y[i] + k2/2)
        k4 = h * f(t[i] + h, y[i] + k3)
        y[i+1] = y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    return t, y

def TestRungeKutta4():
    # Test case: dy/dt = y, y(0) = 1. Solution is y = e^t.
    def f(t, y):
        return y
    
    t, y = rungekutta4(f, t0=0, y0=1, tf=2, n=4)
    t1, y1 = rungekutta4(f, t0=0, y0=1, tf=2, n=8)
    t2, y2 = rungekutta4(f, t0=0, y0=1, tf=2, n=16)
    y_exact = np.exp(2)
    error = np.abs(y[-1, 0] - y_exact)
    error1 = np.abs(y1[-1, 0] - y_exact)
    error2 = np.abs(y2[-1, 0] - y_exact)
    print(f"Function: dy/dt = y, Initial condition: y(0) = 1, Time interval: [0, 2]")
    print(f"Exact solution at t=2: {y_exact:.5f}")
    print(f"RK4 method with n=4: y(2) = {y[-1, 0]:.5f}, error = {error:.5f}")
    print(f"RK4 method with n=8: y(2) = {y1[-1, 0]:.5f}, error = {error1:.5f}")
    print(f"RK4 method with n=16: y(2) = {y2[-1, 0]:.5f}, error = {error2:.5f}")
    print("Test passed." if error1 < error and error2 < error1 else "Test failed.")


if __name__ == "__main__":
    TestEuler()
    TestRungeKutta4()