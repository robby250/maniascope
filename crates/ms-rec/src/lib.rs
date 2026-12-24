//! The recommender: evidence from the player's scores, the fitted models, lists.
pub mod builder;
pub mod catalog;
pub mod cleanup;
pub mod converts;
pub mod dans;
pub mod o2jam;
pub mod engine;
pub mod evidence;
pub mod history;
pub mod modcharts;
pub mod navigation;
pub mod pernote;
pub mod pp;
pub mod recommender;
pub mod ranked;
pub mod rows;
pub mod saved;
pub mod shown;
pub mod stats;
pub mod worker;

#[cfg(test)]
extern crate self as ms_rec;
#[cfg(test)]
#[allow(dead_code)]
mod testkit;
