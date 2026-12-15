use hartii_kawpow::vk::Vk;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("info") => {
            let vk = Vk::new(0).unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(2) });
            let i = &vk.info;
            println!("device: {} (vendor {:#x}, type {}, api {}.{})", i.name, i.vendor_id, i.device_type, i.api_version >> 22, (i.api_version >> 12) & 0x3ff);
            println!("maxStorageBufferRange {} maxAlloc {} sharedMem {} wgInv {} wgSize {:?} push {}", i.max_storage_buffer_range, i.max_alloc_size, i.max_compute_shared, i.max_wg_invocations, i.max_wg_size, i.max_push_constants);
            for (n, h) in i.heaps.iter().enumerate() { println!("heap {} size {} MiB flags {:#x}", n, h.size >> 20, h.flags); }
            for (n, t) in i.mem_types.iter().enumerate() { println!("type {} flags {:#x} heap {}", n, t.flags, t.heap); }
        }
        _ => eprintln!("usage: hartii-kawpow info"),
    }
}
