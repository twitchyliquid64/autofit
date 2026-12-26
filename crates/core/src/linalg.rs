//! Linear algebra for the least squares fits, and the least squares fit
//! of a column to other columns.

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

/// Returns the sum of the products of the differences of the values from
/// their means.
fn centred_dot(a: &[f64], mean_a: f64, b: &[f64], mean_b: f64) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - mean_a) * (y - mean_b))
        .sum()
}

/// The least squares fit `offset + sum of scales[i] * columns[i]` of a
/// column of targets to `N` columns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LinearFit<const N: usize> {
    /// The constant term.
    pub(crate) offset: f64,
    /// The coefficient of each column.
    pub(crate) scales: [f64; N],
}

impl<const N: usize> LinearFit<N> {
    /// Returns the fit of the targets to the columns, or `None` if the
    /// columns are linearly dependent, if a column is constant, if there
    /// is no row, or if the fit is not finite.
    ///
    /// The fit of the scales uses the values minus their means, so the
    /// offset comes from the means.
    pub(crate) fn of(columns: [&[f64]; N], targets: &[f64]) -> Option<Self> {
        let count = targets.len() as f64;
        let mean = |values: &[f64]| values.iter().sum::<f64>() / count;
        let means = columns.map(mean);
        let target_mean = mean(targets);
        let centred = || columns.iter().zip(&means);
        let products: Vec<Vec<f64>> = centred()
            .map(|(a, mean_a)| {
                centred()
                    .map(|(b, mean_b)| centred_dot(a, *mean_a, b, *mean_b))
                    .collect()
            })
            .collect();
        let with_targets: Vec<f64> = centred()
            .map(|(a, mean_a)| centred_dot(a, *mean_a, targets, target_mean))
            .collect();
        Self::from_sums(means, target_mean, &products, &with_targets)
    }

    /// Returns the fit from the sums over the rows: the mean of each
    /// column, the mean of the targets, `products[i][j]`, the sum of the
    /// products of column `i` and column `j`, and `with_targets[i]`, the
    /// sum of the products of column `i` and the targets. The values in
    /// each product are the differences from the means. Returns `None` if
    /// `products` is not positive definite or if the fit is not finite.
    pub(crate) fn from_sums(
        means: [f64; N],
        target_mean: f64,
        products: &[Vec<f64>],
        with_targets: &[f64],
    ) -> Option<Self> {
        let scales: [f64; N] = solve_cholesky(products, with_targets)?
            .try_into()
            .expect("the solution has one value for each column");
        let offset = target_mean - dot(&scales, &means);
        (offset.is_finite() && scales.iter().all(|scale| scale.is_finite()))
            .then_some(Self { offset, scales })
    }

    /// Returns the sum over the rows of the squares of the differences
    /// between the targets and the fit.
    pub(crate) fn squared_error(&self, columns: [&[f64]; N], targets: &[f64]) -> f64 {
        targets
            .iter()
            .enumerate()
            .map(|(row, target)| {
                let fitted: f64 = self
                    .scales
                    .iter()
                    .zip(&columns)
                    .map(|(scale, column)| scale * column[row])
                    .sum();
                (target - self.offset - fitted).powi(2)
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_to_one_column_is_the_line_of_the_targets() {
        let x = [0.0, 1.0, 2.0, 5.0];
        let y = x.map(|x| 3.0 - 2.0 * x);
        let fit = LinearFit::of([&x], &y).unwrap();
        let [scale] = fit.scales;
        assert!((fit.offset - 3.0).abs() < 1e-12 && (scale + 2.0).abs() < 1e-12);
        assert!(fit.squared_error([&x], &y) < 1e-20);
    }

    #[test]
    fn the_fit_to_two_columns_has_the_scale_of_each_column() {
        let u = [0.5, 1.0, 2.0, 3.0, 4.5];
        let squares = u.map(|u| u * u);
        let y = u.map(|u| 1.0 + 4.0 * u - 0.5 * u * u);
        let fit = LinearFit::of([&u, &squares], &y).unwrap();
        let [a, b] = fit.scales;
        assert!((fit.offset - 1.0).abs() < 1e-9);
        assert!((a - 4.0).abs() < 1e-9 && (b + 0.5).abs() < 1e-9);
    }

    #[test]
    fn the_squared_error_is_the_part_of_the_targets_that_the_fit_omits() {
        let x = [-1.0, 0.0, 1.0];
        let fit = LinearFit::of([&x], &[1.0, -2.0, 1.0]).unwrap();
        assert!((fit.squared_error([&x], &[1.0, -2.0, 1.0]) - 6.0).abs() < 1e-12);
    }

    #[test]
    fn a_constant_column_has_no_fit() {
        assert!(LinearFit::of([&[2.0, 2.0, 2.0]], &[1.0, 2.0, 3.0]).is_none());
    }

    #[test]
    fn dependent_columns_have_no_fit() {
        let x = [0.0, 1.0, 2.0, 4.0];
        let double = x.map(|x| 2.0 * x);
        assert!(LinearFit::of([&x, &double], &[1.0, 2.0, 4.0, 3.0]).is_none());
    }

    #[test]
    fn no_row_has_no_fit() {
        assert!(LinearFit::of([&[]], &[]).is_none());
    }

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
