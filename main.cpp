#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
using namespace std;

typedef vector<vector<double>> Matrix;

void printMatrix(const Matrix& M) {
    int rows = M.size(), cols = M[0].size();
    for (int i = 0; i < rows; i++) {
        cout << "  [ ";
        for (int j = 0; j < cols; j++)
            cout << fixed << setprecision(4) << setw(10) << M[i][j] << " ";
        cout << "]\n";
    }
}

Matrix readMatrix(int rows, int cols, const string& label = "A") {
    Matrix M(rows, vector<double>(cols));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            cout << label << (i + 1) << (j + 1) << " = ";
            cin >> M[i][j];
        }
    return M;
}

// ── 1. Solve linear system ────────────────────────────────────────────────────
void solveLinearSystem() {
    int n;
    cout << "Enter number of equations: ";
    cin >> n;

    vector<vector<double>> A(n, vector<double>(n + 1));
    cout << "\nEnter augmented matrix [A|b]:\n";
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cout << "A" << (i + 1) << (j + 1) << " = ";
            cin >> A[i][j];
        }
        cout << "b" << (i + 1) << " = ";
        cin >> A[i][n];
    }

    for (int col = 0; col < n; col++) {
        int pivot = col;
        for (int row = col + 1; row < n; row++)
            if (abs(A[row][col]) > abs(A[pivot][col])) pivot = row;
        swap(A[col], A[pivot]);

        if (A[col][col] == 0) { cout << "No unique solution exists.\n"; return; }

        for (int row = col + 1; row < n; row++) {
            double factor = A[row][col] / A[col][col];
            for (int k = col; k <= n; k++)
                A[row][k] -= factor * A[col][k];
        }
    }

    vector<double> x(n);
    for (int i = n - 1; i >= 0; i--) {
        x[i] = A[i][n];
        for (int j = i + 1; j < n; j++) x[i] -= A[i][j] * x[j];
        x[i] /= A[i][i];
    }

    cout << "\nSolution:\n";
    for (int i = 0; i < n; i++)
        cout << "  x" << (i + 1) << " = " << fixed << setprecision(4) << x[i] << "\n";
}

// ── 2. Inverse matrix (Gauss-Jordan on [A|I]) ────────────────────────────────
void inverseMatrix() {
    int n;
    cout << "Enter matrix size n: ";
    cin >> n;

    cout << "\nEnter matrix A (" << n << "x" << n << "):\n";
    Matrix A = readMatrix(n, n);

    // Build augmented [A | I]
    Matrix aug(n, vector<double>(2 * n, 0.0));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) aug[i][j] = A[i][j];
        aug[i][n + i] = 1.0;
    }

    for (int col = 0; col < n; col++) {
        int pivot = col;
        for (int row = col + 1; row < n; row++)
            if (abs(aug[row][col]) > abs(aug[pivot][col])) pivot = row;
        swap(aug[col], aug[pivot]);

        if (abs(aug[col][col]) < 1e-12) { cout << "Matrix is singular — no inverse.\n"; return; }

        double diag = aug[col][col];
        for (int k = 0; k < 2 * n; k++) aug[col][k] /= diag;

        for (int row = 0; row < n; row++) {
            if (row == col) continue;
            double factor = aug[row][col];
            for (int k = 0; k < 2 * n; k++)
                aug[row][k] -= factor * aug[col][k];
        }
    }

    cout << "\nInverse matrix A^-1:\n";
    Matrix inv(n, vector<double>(n));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) inv[i][j] = aug[i][n + j];
    printMatrix(inv);
}

// ── 3. Determinant (Gaussian elimination) ────────────────────────────────────
void determinant() {
    int n;
    cout << "Enter matrix size n: ";
    cin >> n;

    cout << "\nEnter matrix A (" << n << "x" << n << "):\n";
    Matrix A = readMatrix(n, n);

    double det = 1.0;
    for (int col = 0; col < n; col++) {
        int pivot = col;
        for (int row = col + 1; row < n; row++)
            if (abs(A[row][col]) > abs(A[pivot][col])) pivot = row;
        if (pivot != col) { swap(A[col], A[pivot]); det *= -1; }

        if (abs(A[col][col]) < 1e-12) { cout << "det(A) = 0\n"; return; }

        det *= A[col][col];
        for (int row = col + 1; row < n; row++) {
            double factor = A[row][col] / A[col][col];
            for (int k = col; k < n; k++)
                A[row][k] -= factor * A[col][k];
        }
    }

    cout << "\ndet(A) = " << fixed << setprecision(4) << det << "\n";
}

// ── 4. Matrix multiplication ──────────────────────────────────────────────────
void multiplyMatrices() {
    int rA, cA, rB, cB;
    cout << "Enter dimensions of A (rows cols): "; cin >> rA >> cA;
    cout << "Enter dimensions of B (rows cols): "; cin >> rB >> cB;
    if (cA != rB) { cout << "Incompatible dimensions: A columns must equal B rows.\n"; return; }

    cout << "\nEnter matrix A (" << rA << "x" << cA << "):\n";
    Matrix A = readMatrix(rA, cA, "A");
    cout << "\nEnter matrix B (" << rB << "x" << cB << "):\n";
    Matrix B = readMatrix(rB, cB, "B");

    Matrix C(rA, vector<double>(cB, 0.0));
    for (int i = 0; i < rA; i++)
        for (int j = 0; j < cB; j++)
            for (int k = 0; k < cA; k++)
                C[i][j] += A[i][k] * B[k][j];

    cout << "\nA x B =\n";
    printMatrix(C);
}

// ── 5. Transpose ──────────────────────────────────────────────────────────────
void transposeMatrix() {
    int rows, cols;
    cout << "Enter matrix dimensions (rows cols): "; cin >> rows >> cols;

    cout << "\nEnter matrix A (" << rows << "x" << cols << "):\n";
    Matrix A = readMatrix(rows, cols);

    Matrix T(cols, vector<double>(rows));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) T[j][i] = A[i][j];

    cout << "\nA^T =\n";
    printMatrix(T);
}

// ── Menu ──────────────────────────────────────────────────────────────────────
int main() {
    int choice;
    do {
        cout << "\n========================================\n";
        cout << "       Matrix Operations Menu\n";
        cout << "========================================\n";
        cout << "  1. Solve linear system (Ax = b)\n";
        cout << "  2. Inverse matrix\n";
        cout << "  3. Determinant\n";
        cout << "  4. Matrix multiplication\n";
        cout << "  5. Transpose\n";
        cout << "  0. Exit\n";
        cout << "----------------------------------------\n";
        cout << "Choose an option: ";
        cin >> choice;
        cout << "\n";

        switch (choice) {
            case 1: solveLinearSystem(); break;
            case 2: inverseMatrix();     break;
            case 3: determinant();       break;
            case 4: multiplyMatrices();  break;
            case 5: transposeMatrix();   break;
            case 0: cout << "Goodbye!\n"; break;
            default: cout << "Invalid option, try again.\n";
        }
    } while (choice != 0);

    return 0;
}
