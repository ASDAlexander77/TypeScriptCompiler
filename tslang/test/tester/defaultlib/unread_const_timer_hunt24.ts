// #2354: a timer in a const the program never reads
const t = setTimeout(() => {
    console.log("done.");
}, 1);
