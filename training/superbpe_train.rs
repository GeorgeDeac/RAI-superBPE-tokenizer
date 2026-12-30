//! Exact greedy second-stage BPE. Compile with rustc -O --edition 2021.
//! Candidate positions are sorted by corpus order. A pair's count can only
//! decrease after its youngest constituent is created, so the heap can store
//! upper bounds and recheck stale counts lazily when popping a candidate.
use std::{cmp::Reverse, collections::{BinaryHeap, HashSet}, env, fs, io::{self, Write}};

#[derive(Clone, Copy, Default)]
struct Node { id: u32, prev: u32, next: u32, doc: u32 }
type Heap = BinaryHeap<(usize, Reverse<(u32,u32)>, Vec<u32>)>;

fn enqueue(heap: &mut Heap, a: u32, b: u32, positions: &mut Vec<u32>, threshold: usize) {
    if positions.len() >= threshold {
        heap.push((positions.len(),Reverse((a,b)),std::mem::take(positions)));
    } else {
        positions.clear();
    }
}

fn initial(nodes: &[Node], eligible: &[bool], limit: usize, threshold: usize) -> Heap {
    // Radix partitioning avoids a hash table of hundreds of millions of rare pairs.
    let mut groups = vec![Vec::<(u32,u32)>::new(); 256];
    for (pos,w) in nodes.windows(2).enumerate() {
        let (a,b) = (w[0].id,w[1].id);
        if eligible[a as usize] && eligible[b as usize] {
            groups[a as usize % 256].push((pos as u32, ((a >> 8) << 18) | b));
        }
    }
    let mut heap = Heap::new();
    let mut rows = vec![Vec::<(u32,u32)>::new(); limit.div_ceil(256)];
    let mut by_right = vec![Vec::<u32>::new(); limit];
    let mut seen = Vec::new();
    for (bucket,items) in groups.into_iter().enumerate() {
        for (pos,key) in items {
            rows[(key>>18) as usize].push((pos,key & ((1<<18)-1)));
        }
        for (index,row) in rows.iter_mut().enumerate() {
            let a = (index*256+bucket) as u32;
            for (p,b) in row.drain(..) {
                let v = &mut by_right[b as usize];
                if v.is_empty() { seen.push(b); }
                v.push(p);
            }
            for b in seen.drain(..) {
                enqueue(&mut heap,a,b,&mut by_right[b as usize],threshold);
            }
        }
    }
    heap
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 6, "train.u32 pieces.tsv rules.tsv target min_docs");
    let target: usize = args[4].parse().unwrap();
    let min_docs: usize = args[5].parse().unwrap();
    assert!(min_docs>0 && target <= 1<<18);
    let mut pieces = vec![];
    let mut eligible = vec![];
    let mut expansion = vec![];
    for line in fs::read_to_string(&args[2])?.lines() {
        let mut f = line.split('\t');
        let allowed = f.next().unwrap();
        let symbol = f.next().unwrap();
        if allowed == "-" {
            let mut ids = vec![];
            for id in symbol.split(',') {
                let i: u32 = id.parse().unwrap();
                assert!((i as usize)<pieces.len());
                ids.push(i);
            }
            expansion.push(ids);
        } else {
            assert_eq!(expansion.len(),pieces.len());
            expansion.push(vec![pieces.len() as u32]);
            pieces.push(symbol.to_owned());
            eligible.push(allowed=="1");
        }
    }
    assert!(pieces.len() < target && !eligible[0] && !eligible[1]);
    let mut unique: HashSet<_> = pieces.iter().cloned().collect();
    assert_eq!(unique.len(), pieces.len());
    let bytes = fs::read(&args[1])?;
    assert_eq!(bytes.len()%4, 0);
    let mut nodes = Vec::with_capacity(bytes.len()/4+1);
    nodes.push(Node::default()); // sentinel for removed positions
    let mut doc = 0;
    for raw in bytes.chunks_exact(4) {
        let id = u32::from_le_bytes(raw.try_into().unwrap());
        for &piece in &expansion[id as usize] {
            let p = u32::try_from(nodes.len()).unwrap();
            nodes.push(Node { id:piece, prev:p-1, next:p.checked_add(1).unwrap(), doc });
        }
        if id==1 { doc+=1; }
    }
    drop(bytes);
    assert_eq!(nodes.last().unwrap().id,1);
    nodes.last_mut().unwrap().next=0;
    eprintln!("{} positions, {} documents",nodes.len()-1,doc);
    let mut heap = initial(&nodes, &eligible, pieces.len(), min_docs);
    eprintln!("{} candidates above frequency threshold",heap.len());
    let mut file = io::BufWriter::new(fs::File::create(&args[3])?);
    let mut around = vec![Vec::<u32>::new(); 2*target];
    let mut touched = Vec::new();
    while pieces.len() < target {
        let (upper,Reverse((a,b)),mut pos) = heap.pop().expect("insufficient supported pairs");
        let (mut docs,mut last) = (0,u32::MAX);
        pos.retain(|&p| {
            let n = nodes[p as usize];
            if n.id!=a || nodes[n.next as usize].id!=b { return false; }
            if n.doc!=last { docs+=1; last=n.doc; }
            true
        });
        if docs < min_docs { continue; }
        if pos.len()!=upper {
            enqueue(&mut heap,a,b,&mut pos,min_docs);
            continue;
        }
        let piece = pieces[a as usize].clone()+&pieces[b as usize];
        if !unique.insert(piece.clone()) { continue; }
        let new = pieces.len() as u32;
        pieces.push(piece);
        eligible.push(true);
        // Left-to-right resolves overlapping repetitions. Build neighbor lists
        // only after every replacement, so even (new,new) is counted once.
        pos.retain(|&p| {
            let i = p as usize;
            if nodes[i].id!=a { return false; }
            let j = nodes[i].next as usize;
            assert_eq!(nodes[j].id,b);
            let k = nodes[j].next;
            nodes[i].id = new;
            nodes[i].next = k;
            nodes[k as usize].prev = p;
            nodes[j].id = 0;
            true
        });
        writeln!(file,"{}\t{}\t{}\t{}\t{}",a,b,upper,docs,pos.len())?;
        for p in pos {
            let n = nodes[p as usize];
            let l = nodes[n.prev as usize].id as usize;
            let r = nodes[n.next as usize].id as usize;
            for (k,v) in [(l,n.prev),(r+target,p)] {
                if !eligible[k%target] || k==new as usize { continue; }
                if around[k].is_empty() { touched.push(k); }
                around[k].push(v);
            }
        }
        for k in touched.drain(..) {
            let (left,right) = if k < target {(k as u32,new)} else {(new,(k-target) as u32)};
            enqueue(&mut heap,left,right,&mut around[k],min_docs);
        }
        if pieces.len()%4000==0 {
            eprintln!("vocab {} | last pair {} occurrences, {} docs",pieces.len(),upper,docs);
        }
    }
    file.flush()
}
