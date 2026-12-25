Module.arguments = new URLSearchParams(location.search).getAll('arg');
Module.onExit = (code) => console.log('EXIT ' + code);
