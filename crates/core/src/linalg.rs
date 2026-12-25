//! Linear algebra for the least squares fits.

/// Returns the sum of the products of the values.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Returns the lower triangular factor `l` with `a = l l^T` of the first `n`
/// rows and columns of a symmetric matrix, or `None` if the matrix is not
/// positive definite. The function does not read the values above the
/// diagonal of `a`.
fn cholesky(a: &[Vec<f64>], n: usize) -> Option<Vec<Vec<f64>>> {
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum = dot(&l[i][..j], &l[j][..j]);
            if i == j {
                let d = a[i][i] - sum;
                if !(d > 0.0 && d.is_finite()) {
                    return None;
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - sum) / l[j][j];
            }
        }
    }
    Some(l)
}

/// Returns the solution `x` of `a x = b` for a symmetric positive definite
/// matrix `a`, by the Cholesky decomposition, or `None` if `a` is not
/// positive definite. The function does not read the values above the
/// diagonal of `a`.
pub(crate) fn solve_cholesky(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let l = cholesky(a, n)?;
    // Solve `l y = b`, then `l^T x = y`.
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (b[i] - dot(&l[i][..i], &y[..i])) / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = ((i + 1)..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (y[i] - sum) / l[i][i];
    }
    Some(x)
}

/// Returns the inverse of a symmetric positive definite matrix by the
/// Cholesky decomposition, or `None` if the matrix is not positive
/// definite.
pub(crate) fn inverse_cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let l = cholesky(a, n)?;
    // The inverse of `l`, which is also lower triangular.
    let mut m = vec![vec![0.0; n]; n];
    for i in 0..n {
        m[i][i] = 1.0 / l[i][i];
        for j in 0..i {
            let sum: f64 = (j..i).map(|k| l[i][k] * m[k][j]).sum();
            m[i][j] = -sum / l[i][i];
        }
    }
    // The inverse of `a` is `m^T m`.
    Some(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (i.max(j)..n).map(|k| m[k][i] * m[k][j]).sum())
                    .collect()
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_positive_definite_system() {
        let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
        let x = solve_cholesky(&a, &[2.0, 1.0]).unwrap();
        assert!((x[0] - 0.5).abs() < 1e-12 && x[1].abs() < 1e-12);
    }

    #[test]
    fn the_inverse_times_the_matrix_is_the_identity() {
        let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
        let inverse = inverse_cholesky(&a).unwrap();
        let product = |i: usize, j: usize| dot(&inverse[i], &[a[0][j], a[1][j]]);
        assert!((product(0, 0) - 1.0).abs() < 1e-12 && product(0, 1).abs() < 1e-12);
        assert!((product(1, 1) - 1.0).abs() < 1e-12 && product(1, 0).abs() < 1e-12);
    }

    #[test]
    fn a_matrix_that_is_not_positive_definite_has_no_solution() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(solve_cholesky(&a, &[1.0, 1.0]).is_none());
        assert!(inverse_cholesky(&a).is_none());
    }
}
