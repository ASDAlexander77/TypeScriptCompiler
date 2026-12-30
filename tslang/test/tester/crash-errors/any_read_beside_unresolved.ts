// only this error, none of the helpers that read an `any` (#2795)
const v: any = { a: 1 };
const x = v.a;
missing();
