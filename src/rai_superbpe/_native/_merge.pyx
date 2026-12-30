"""Ordered, leftmost SuperBPE merges on stage-one integer IDs."""
from libc.stdint cimport uint32_t, uint64_t
from libcpp.vector cimport vector
from libcpp.queue cimport priority_queue

cdef struct Entry:
    uint32_t a
    uint32_t b
    uint32_t rank

cdef struct Node:
    uint32_t token
    uint32_t prev
    uint32_t next


cdef class RankedPairs:
    cdef vector[Entry] table
    cdef vector[uint32_t] output
    cdef uint32_t cutoff, mask

    def __init__(self, cutoff, rules, permutation):
        cdef uint32_t a, b, slot, rank, capacity = 1
        if not (128 < cutoff and cutoff + len(rules) == len(permutation) < 1<<24):
            raise ValueError("Invalid vocabulary size")
        self.cutoff = cutoff
        self.output = permutation
        while capacity < 4*len(rules):
            capacity *= 2
        self.mask = capacity - 1
        self.table.assign(capacity, Entry(0,0,0))
        for rank, (a,b) in enumerate(rules, cutoff):
            if a >= rank or b >= rank or a < 128 or b < 128:
                raise ValueError("Invalid merge order")
            slot = self.slot(a,b)
            if self.table[slot].rank:
                raise ValueError("Duplicate merge")
            self.table[slot] = Entry(a,b,rank)

    cdef inline uint32_t slot(self, uint32_t a, uint32_t b) noexcept nogil:
        cdef uint32_t i = (a * <uint32_t>2654435761 ^ b * <uint32_t>2246822519) & self.mask
        while self.table[i].rank and (self.table[i].a != a or self.table[i].b != b):
            i = (i+1) & self.mask
        return i

    cdef inline int add(self, priority_queue[uint64_t]& q, Node* x, uint32_t i) except -1 nogil:
        cdef uint32_t rank = self.table[self.slot(x[i].token,x[x[i].next].token)].rank
        # Invert the key for a min queue. Lower ranks win, then lower positions.
        if rank:
            q.push(~((<uint64_t>rank<<32) | i))
        return 0

    cdef uint32_t reduce(self, Node* x, uint32_t n) except? 0 nogil:
        cdef priority_queue[uint64_t] q
        cdef uint64_t item
        cdef uint32_t i,j,k,rank,remaining=n
        for i in range(1,n):
            self.add(q,x,i)
        while not q.empty():
            item = ~q.top()
            q.pop()
            rank = <uint32_t>(item>>32)
            i = <uint32_t>item
            j = x[i].next
            if j == 0 or self.table[self.slot(x[i].token,x[j].token)].rank != rank:
                continue  # stale neighbor
            k = x[j].next
            x[i].token = rank
            x[i].next = k
            x[j].next = 0
            remaining -= 1
            if k:
                x[k].prev = i
                self.add(q,x,i)
            if x[i].prev:
                self.add(q,x,x[i].prev)
        return remaining

    def merge(self, list tokens):
        cdef uint32_t i,n,t,size
        cdef vector[Node] x
        cdef list out
        if not tokens:
            return []
        if len(tokens) >= (1<<32)-1:
            raise OverflowError("Document too large")
        n = len(tokens)
        x.resize(n+1)
        for i in range(1,n+1):
            t = tokens[i-1]
            if t >= self.cutoff:
                raise ValueError("Expected stage-one IDs")
            x[i] = Node(t,i-1,i+1)
        x[n].next = 0
        with nogil:
            size = self.reduce(&x[0],n)
        out = [None]*size
        i = 1
        for t in range(size):
            out[t] = self.output[x[i].token]
            i = x[i].next
        return out
