//! The arguments that select the method of the fit of the constants. The
//! `fit` command and the `refine` command share them.

use autofit_core::{FitMethod, GradientOptions};
use clap::{Args, ValueEnum};

/// The name of a method of the fit of the constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MethodName {
    /// Levenberg-Marquardt
    Lm,
    /// A gradient descent with a few steps and a few learning rates
    Gradient,
}

/// The arguments of the method of the fit of the constants.
#[derive(Args)]
pub struct MethodArgs {
    /// The method of the fit of the constants of a new model
    #[arg(long, value_enum, default_value_t = MethodName::Lm)]
    fit_method: MethodName,
    /// The largest number of steps of one gradient descent
    #[arg(long, value_name = "N", default_value_t = GradientOptions::default().steps)]
    gradient_steps: usize,
    /// The largest number of steps of the gradient descent of the `fit`
    /// strategy
    #[arg(long, value_name = "N", default_value_t = GradientOptions::default().long_steps)]
    gradient_long_steps: usize,
    /// The learning rates of the gradient descent, separated by commas.
    /// Each step uses the learning rate that gives the lowest loss
    /// (default: 1,0.25,0.0625,0.015625)
    #[arg(long, value_name = "RATES", value_delimiter = ',')]
    gradient_rates: Vec<f64>,
}

impl MethodArgs {
    /// Returns the method of the fit. The arguments of the gradient
    /// descent have no effect on the other method.
    pub fn fit_method(&self) -> FitMethod {
        match self.fit_method {
            MethodName::Lm => FitMethod::LevenbergMarquardt,
            MethodName::Gradient => {
                let default = GradientOptions::default();
                FitMethod::GradientDescent(GradientOptions {
                    steps: self.gradient_steps,
                    long_steps: self.gradient_long_steps,
                    rates: if self.gradient_rates.is_empty() {
                        default.rates
                    } else {
                        self.gradient_rates.clone()
                    },
                })
            }
        }
    }
}
