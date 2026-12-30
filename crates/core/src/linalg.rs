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

/// [`solve_sparse_cholesky`] solves a matrix with fewer rows with
/// [`solve_cholesky`]: the search for the zeros costs more than it saves.
const MIN_ORDERED_ROWS: usize = 64;

/// A row with a value that is not 0 in more than one column of this
/// number is a dense row for [`sparse_order`].
const DENSE_ROW_RATIO: usize = 4;

/// Returns the order of the rows and columns of a symmetric matrix that
/// keeps the factor of [`envelope_cholesky`] small. The function reads
/// only the values up to the diagonal of `a`.
///
/// Two rows are connected if the value of the matrix for them is not 0.
/// The order has each group of connected rows together, and the dense
/// rows last. A dense row is connected to many rows, so it does not count
/// for the groups. For the normal equations of a model with an embedding
/// over a category of the row, the entries for one variant are one group.
fn sparse_order(a: &[Vec<f64>]) -> Vec<usize> {
    let n = a.len();
    let pairs = || {
        a.iter().enumerate().flat_map(|(i, row)| {
            row[..i]
                .iter()
                .enumerate()
                .filter(|(_, value)| **value != 0.0)
                .map(move |(j, _)| (i, j))
        })
    };
    let mut degree = vec![0_usize; n];
    pairs().for_each(|(i, j)| {
        degree[i] += 1;
        degree[j] += 1;
    });
    let dense = |i: usize| degree[i] * DENSE_ROW_RATIO > n;
    // The first row of the group of each row. A row with a smaller index
    // is the parent of a row, so the root of a group is its first row.
    let mut parent: Vec<usize> = (0..n).collect();
    let root = |parent: &mut [usize], mut i: usize| {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    };
    pairs()
        .filter(|(i, j)| !dense(*i) && !dense(*j))
        .for_each(|(i, j)| {
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a.max(b)] = a.min(b);
        });
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|i| {
        if dense(*i) {
            (1, 0, *i)
        } else {
            (0, root(&mut parent, *i), *i)
        }
    });
    order
}

/// The lower triangular factor of a symmetric matrix with many zeros.
/// Each row has the values from its first value that is not 0 in the
/// matrix to the diagonal. The factor has no other value that is not 0.
struct Envelope {
    /// The column of the first value of each row.
    first: Vec<usize>,
    /// The values of each row, from the column `first` to the diagonal.
    rows: Vec<Vec<f64>>,
}

/// Returns the lower triangular factor `l` with `p a p^T = l l^T`, or
/// `None` if the matrix is not positive definite. `p` moves the row
/// `order[i]` of `a` to the row `i`. The function reads only the values up
/// to the diagonal of `a`.
///
/// The cost of a row is in proportion to the square of the number of its
/// values, so a matrix of separate blocks costs the sum of the costs of
/// the blocks.
fn envelope_cholesky(a: &[Vec<f64>], order: &[usize]) -> Option<Envelope> {
    let at = |i: usize, j: usize| {
        let (p, q) = (order[i], order[j]);
        a[p.max(q)][p.min(q)]
    };
    let n = order.len();
    let mut first: Vec<usize> = Vec::with_capacity(n);
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let start = (0..i).find(|j| at(i, *j) != 0.0).unwrap_or(i);
        let mut row = Vec::with_capacity(i - start + 1);
        for j in start..i {
            // The columns that the rows `i` and `j` both have.
            let common = start.max(first[j]);
            let sum = dot(
                &row[common - start..j - start],
                &rows[j][common - first[j]..j - first[j]],
            );
            row.push((at(i, j) - sum) / rows[j][j - first[j]]);
        }
        let d = at(i, i) - dot(&row, &row);
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        row.push(d.sqrt());
        first.push(start);
        rows.push(row);
    }
    Some(Envelope { first, rows })
}

/// Returns the solution `x` of `a x = b` for a symmetric positive definite
/// matrix `a` with many zeros, or `None` if `a` is not positive definite.
/// The function reads only the values up to the diagonal of `a`, so each
/// row of `a` can end at the diagonal.
///
/// The solution is that of [`solve_cholesky`]. The function does not
/// calculate the values of the factor that are 0 because of the zeros of
/// `a`. For a matrix with no zeros, the cost is the same.
pub(crate) fn solve_sparse_cholesky(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n < MIN_ORDERED_ROWS {
        return solve_cholesky(a, b);
    }
    let order = sparse_order(&a[..n]);
    let Envelope { first, rows } = envelope_cholesky(a, &order)?;
    let diagonal = |i: usize| rows[i][i - first[i]];
    // Solve `l y = p b`, then `l^T x = y`.
    let mut y = vec![0.0; n];
    for i in 0..n {
        let sum = dot(&rows[i][..i - first[i]], &y[first[i]..i]);
        y[i] = (b[order[i]] - sum) / diagonal(i);
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = ((i + 1)..n)
            .filter(|k| first[*k] <= i)
            .map(|k| rows[k][i - first[k]] * x[k])
            .sum();
        x[i] = (y[i] - sum) / diagonal(i);
    }
    let mut solution = vec![0.0; n];
    order
        .iter()
        .zip(&x)
        .for_each(|(position, value)| solution[*position] = *value);
    Some(solution)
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

    /// Returns `j^T j` plus the identity matrix, with each row up to the
    /// diagonal, for a matrix `j` with `count` columns.
    fn normal_matrix(j: &[Vec<f64>], count: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|a| {
                (0..=a)
                    .map(|b| {
                        let sum: f64 = j.iter().map(|row| row[a] * row[b]).sum();
                        if a == b { sum + 1.0 } else { sum }
                    })
                    .collect()
            })
            .collect()
    }

    /// Returns a number in `[-1, 1]` that depends on `i` only.
    fn scattered(i: usize) -> f64 {
        ((i * 7919 + 13) % 201) as f64 / 100.0 - 1.0
    }

    #[test]
    fn the_solution_of_a_matrix_with_blocks_is_the_dense_solution() {
        // 8 blocks of 9 columns, then 8 dense columns in the middle of
        // the last block. A row of `j` has values for one block and for
        // each dense column.
        let (blocks, width, dense) = (8, 9, 8);
        let count = blocks * width + dense;
        let is_dense = |column: usize| (60..60 + dense).contains(&column);
        let block_of = |column: usize| {
            let position = if column < 60 { column } else { column - dense };
            position / width
        };
        let j: Vec<Vec<f64>> = (0..200)
            .map(|row| {
                (0..count)
                    .map(|column| {
                        if is_dense(column) || block_of(column) == row % blocks {
                            scattered(row * count + column)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let a = normal_matrix(&j, count);
        let b: Vec<f64> = (0..count).map(scattered).collect();
        // The order has each block together and the dense columns last.
        let order = sparse_order(&a);
        assert!(
            order[blocks * width..]
                .iter()
                .all(|column| is_dense(*column))
        );
        order[..blocks * width]
            .chunks(width)
            .for_each(|block| assert!(block.iter().all(|c| block_of(*c) == block_of(block[0]))));
        // The factor has no value for two columns of different blocks.
        let envelope = envelope_cholesky(&a, &order).unwrap();
        let values: usize = envelope.rows.iter().map(Vec::len).sum();
        let block_values = blocks * width * (width + 1) / 2;
        let dense_values = (blocks * width..count).map(|i| i + 1).sum::<usize>();
        assert_eq!(values, block_values + dense_values);
        let expected = solve_cholesky(&a, &b).unwrap();
        let found = solve_sparse_cholesky(&a, &b).unwrap();
        found
            .iter()
            .zip(&expected)
            .for_each(|(x, y)| assert!((x - y).abs() < 1e-9, "{x} {y}"));
    }

    #[test]
    fn the_solution_of_a_small_matrix_is_the_dense_solution() {
        let a = vec![vec![4.0], vec![2.0, 3.0], vec![0.0, 1.0, 5.0]];
        let b = [2.0, 1.0, -3.0];
        assert_eq!(solve_sparse_cholesky(&a, &b), solve_cholesky(&a, &b));
        let indefinite = vec![vec![1.0], vec![2.0, 1.0]];
        assert!(solve_sparse_cholesky(&indefinite, &[1.0, 1.0]).is_none());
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
