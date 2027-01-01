//! One number for a whole graph description, with which tests say that two graphs are the same.

use super::GraphBuilder;
use crate::sha256::Sha256;

impl GraphBuilder {
    /// SHA-256 over every section, tensor, node, parameter, dependency, order and setting of this
    /// graph, and over `tag`. The name of the graph is not part of it.
    pub fn fingerprint(&self, tag: &str) -> String {
        let mut h = Sha256::new();
        h.update_str("gaudium-rust-graph-fp-v1");
        h.update_str(tag);
        h.update_u64(self.device_type() as u64);
        h.update_u64(u64::from(self.no_pipeline_mgmt()));
        // (the decision, not the request or the marks: a graph without kept tensors keeps the key
        // it had before the marks existed)
        h.update_u64(u64::from(self.persistent_reuse_off()));

        let attrs = self.graph_attrs();
        h.update_u64(attrs.len() as u64);
        for &(a, v) in attrs {
            h.update_u64(a as u64);
            h.update_u64(v);
        }

        let sections = self.sections();
        h.update_u64(sections.len() as u64);
        for s in sections {
            h.update_u64(u64::from(s.persistent()));
            h.update_u64(u64::from(s.rmw()));
        }

        let tensors = self.tensors();
        h.update_u64(tensors.len() as u64);
        for t in tensors {
            h.update_str(t.name());
            h.update_u64(t.dtype() as u64);
            h.update_u64(t.tensor_type() as u64);
            h.update_u64(u64::from(t.allow_permutation()));
            h.update_u64(t.dims().len() as u64);
            for &d in t.dims() {
                h.update_u64(d);
            }
            match t.section() {
                None => h.update_u64(0),
                Some((sid, off)) => {
                    h.update_u64(1);
                    h.update_u64(sid.0 as u64);
                    h.update_u64(off);
                }
            }
        }

        let nodes = self.nodes();
        h.update_u64(nodes.len() as u64);
        for n in nodes {
            h.update_str(n.guid());
            h.update_str(n.name());
            h.update_u64(n.inputs().len() as u64);
            for &i in n.inputs() {
                h.update_u64(i.0 as u64);
            }
            h.update_u64(n.outputs().len() as u64);
            for &o in n.outputs() {
                h.update_u64(o.0 as u64);
            }
            h.update_u64(n.params().len() as u64);
            h.update(n.params());
        }

        let deps = self.deps();
        h.update_u64(deps.len() as u64);
        for &(a, b) in deps {
            h.update_u64(a.0 as u64);
            h.update_u64(b.0 as u64);
        }

        let elfs = self.kernel_elf_hashes();
        h.update_u64(elfs.len() as u64);
        for (k, d) in elfs {
            h.update_str(k);
            h.update_str(d);
        }
        if let Some(group) = self.user_exec_group() {
            h.update_str("user-exec-order");
            h.update_u64(u64::from(group));
        }
        let orders = self.node_exec_orders();
        if !orders.is_empty() {
            h.update_str("node-exec-orders");
            h.update_u64(orders.len() as u64);
            for &(n, group, i) in orders {
                h.update_u64(n.0 as u64);
                h.update_u64(u64::from(group));
                h.update_u64(u64::from(i));
            }
        }
        // graphs without extra compiler settings keep the keys they had before the field existed
        let gc_settings = self.gc_settings();
        if !gc_settings.is_empty() {
            h.update_str("gc-settings");
            h.update_u64(gc_settings.len() as u64);
            for (k, v) in gc_settings {
                h.update_str(k);
                h.update_str(v);
            }
        }
        let dep_groups = self.dep_groups();
        if !dep_groups.is_empty() {
            h.update_str("dep-groups");
            h.update_u64(dep_groups.len() as u64);
            for (blk, bld) in dep_groups {
                h.update_u64(blk.len() as u64);
                for &n in blk {
                    h.update_u64(n.0 as u64);
                }
                h.update_u64(bld.len() as u64);
                for &n in bld {
                    h.update_u64(n.0 as u64);
                }
            }
        }
        h.finalize_hex()
    }
}
