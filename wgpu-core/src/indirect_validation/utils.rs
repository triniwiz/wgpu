use smallvec::SmallVec;

pub(crate) struct UniqueIndexScratch {
    small: u64,
    overflow: Option<bit_set::BitSet>,
}

impl UniqueIndexScratch {
    pub(crate) fn new() -> Self {
        Self {
            small: 0,
            overflow: None,
        }
    }

    fn clear(&mut self) {
        self.small = 0;
        if let Some(overflow) = self.overflow.as_mut() {
            overflow.make_empty();
        }
    }

    fn insert(&mut self, index: usize) -> bool {
        if index < u64::BITS as usize {
            let bit = 1u64 << index;
            let inserted = (self.small & bit) == 0;
            self.small |= bit;
            inserted
        } else {
            self.overflow
                .get_or_insert_with(bit_set::BitSet::new)
                .insert(index - u64::BITS as usize)
        }
    }
}

pub(crate) struct UniqueIndex<'a, I: Iterator<Item = usize>> {
    inner: I,
    scratch: &'a mut UniqueIndexScratch,
}

impl<'a, I: Iterator<Item = usize>> UniqueIndex<'a, I> {
    fn new(inner: I, scratch: &'a mut UniqueIndexScratch) -> Self {
        scratch.clear();
        Self { inner, scratch }
    }
}

impl<'a, I: Iterator<Item = usize>> Iterator for UniqueIndex<'a, I> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.find(|&i| self.scratch.insert(i))
    }
}

pub(crate) trait UniqueIndexExt: Iterator<Item = usize> {
    fn unique<'a>(self, scratch: &'a mut UniqueIndexScratch) -> UniqueIndex<'a, Self>
    where
        Self: Sized,
    {
        UniqueIndex::new(self, scratch)
    }
}

impl<T: Iterator<Item = usize>> UniqueIndexExt for T {}

type BufferBarrier<'b> = hal::BufferBarrier<'b, dyn hal::DynBuffer>;

pub(crate) struct BufferBarrierScratch<'b>(SmallVec<[BufferBarrier<'b>; 8]>);

impl<'b> BufferBarrierScratch<'b> {
    pub(crate) fn new() -> Self {
        Self(SmallVec::new())
    }
}

pub(crate) struct BufferBarriers<'a, 'b> {
    scratch: &'a mut BufferBarrierScratch<'b>,
}

impl<'a, 'b> BufferBarriers<'a, 'b> {
    pub(crate) fn new(scratch: &'a mut BufferBarrierScratch<'_>) -> Self {
        // change lifetime of buffer reference, this is safe since `scratch` is empty,
        // it was either just created or it has been cleared on `BufferBarriers::drop`
        let scratch = unsafe {
            core::mem::transmute::<&'a mut BufferBarrierScratch<'_>, &'a mut BufferBarrierScratch<'b>>(
                scratch,
            )
        };
        Self { scratch }
    }

    pub(crate) fn extend(self, iter: impl Iterator<Item = BufferBarrier<'b>>) -> Self {
        self.scratch.0.extend(iter);
        self
    }

    pub(crate) fn encode(self, encoder: &mut dyn hal::DynCommandEncoder) {
        unsafe {
            encoder.transition_buffers(&self.scratch.0);
        }
    }
}

impl<'a, 'b> Drop for BufferBarriers<'a, 'b> {
    fn drop(&mut self) {
        self.scratch.0.clear();
    }
}
