//! movidius-rust as a library: the same modules the command-line program uses.
//!
//! `device` finds sticks, `bootloader` uploads the firmware, `v1` is the device protocol (load a graph, run a
//! tensor, read the result), `graph` reads and BUILDS graph files (data, matrix-multiply and K x K convolution
//! stages), `stick` is the safe way in for a program
//! (it handles boot, reset and graph changes), `own` runs networks on our own firmware instead of Intel's, `glint` is one fixed-weight pass built with it, with a CPU reference.
pub mod bootloader;
pub mod device;
pub mod glint;
pub mod health;
pub mod run;
pub mod server;
pub mod stick;
pub mod graph;
pub mod mvcmd;
pub mod own;
pub mod v1;
pub mod remote;
pub mod service;
